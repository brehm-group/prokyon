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



const char *GetRevisionInfo_pk_model_xflare( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_model_xflare() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}


#include "pk_model_xflare.h"

#include "pk_model_xflare_selector.h"


#include "pk_tools.h"
#include "pk_database.h"


#include "../xflare/descriptors/b1.h"
#include "../xflare/descriptors/b2.h"
#include "../xflare/descriptors/b2_simple.h"
#include "../xflare/descriptors/b2_norm.h"
#include "../xflare/descriptors/b3.h"
#include "../xflare/descriptors/two_body.h"
#include "../xflare/descriptors/three_body.h"
#include "../xflare/descriptors/three_body_wide.h"
#include "../xflare/descriptors/four_body.h"
#include "../xflare/kernels/normalized_dot_product.h"
#include "../xflare/kernels/norm_dot_icm.h"
#include "../xflare/kernels/squared_exponential.h"
#include "../xflare/sparse_gp.h"

#include <algorithm>
#include <array>


#define PK_MODEL_XFLARE_IMPLEMENTATION // Second time to include the PIMPL class declaration
#include "pk_model_xflare.h"







/******************************************************************************************************
****    Initialization and Release    *****************************************************************
******************************************************************************************************/




CPKModel_XFlare::CPKModel_XFlare( CPKInstance & inst, CPKSystem & sys ) : CPKModel( inst, sys ),
		m_fUnitFactor( 1.0 ), m_fNoiseEnergy( 0.0 ), m_fNoiseForce( 0.0 ), m_fNoiseStress( 0.0 ),
		m_bReferenceEnergyOffsetSet( false ), m_fReferenceEnergyOffset( 0.0 ), m_fMaxCutoff( 0.0 ),
		m_iHighErrorEnvs( 0 ), m_fThresholdError( 20.0 ), m_iHistoryRef( 5 ), m_iInitialRef( 2 ),
		m_fThresholdRef( 10.0 ), m_fIntervalRef( 15.0 ), m_fRMScaledLocalExponent( 8.0 ),
		m_iSolverMethod( XFLARE_SOLVER_QR ), m_bCUR( true ), m_bCURSeqScores( true ),
		m_iCURMethod( XFLARE_CUR_KUU ), m_iFrameCap( -1 ), m_iFrameBuffer( 20 ),
		m_iFrameCapMethod( XFLARE_FRAME_CAP_SCALED_LOCAL ), m_iFrameCapRoot( 4 ),
		m_iRefSteps( 0 ), m_fArchiveEnergyFactor( 1.0 / ENER_EV2KJMOL ), m_sArchiveUnit( "eV" ),
		m_bWriteStatisticsFile( true ), m_pStatisticsFile( NULL ),
		m_bWriteArchive( true ), m_bArchiveStarted( false ), m_bRestartStarted( false ),
		m_bWriteClusters( false ), m_bClustersStarted( false ), m_bStateStarted( false ),
		m_bStateOutdated( false ), m_pTrigger( NULL ), m_bHostKernelSet( false ), m_fLast_t_load( -1.0 ),
		m_fLast_t_predict( -1.0 ), m_fLast_t_train( -1.0 ), m_fLast_unc_maxloc( -1.0 ),
		m_fLast_err_mae( -1.0 ), m_fLast_err_rmse( -1.0 ), m_fLast_err_max( -1.0 ),
		m_fLast_err_rmse_s( -1.0 ), m_fLast_err_delta_p( 0.0 ), m_fLast_est_rmse( -1.0 ),
		m_bLastStepML( true ), m_iRunStepsML( 0 ), m_iRunStepsRef( 0 ),
		m_bTrain( true ), m_bTimingNoRestart( false ), m_bBranchLoadFast( false ),
		m_bBranchPredMeanFast( false ), m_bBranchPredVarFast( false ), m_bBranchTrainFast( false ),
		m_bZBLRepulsion( false ), m_fZBLAlpha( 0.95 ), m_bZBLExportPotential( false ),
		m_bExportRadialBasis( false ), m_mZBLManualBondLengths( inst ), m_pImpl( NULL ) {

	// PIMPL idiom
	m_pImpl = new CPKModel_XFlare_Implementation();
}




CPKModel_XFlare::~CPKModel_XFlare() {

	if (m_bModelInitialized) {
		m_IN.pkiprintf_warn( "\nCPKModel_XFlare::~CPKModel_XFlare(): Warning: Model has not been released yet.\n\n" );
		ReleaseModel();
	}

	if (m_pImpl != NULL) {
		delete m_pImpl;
		m_pImpl = NULL;
	}
}




int CPKModel_XFlare::SetPredictEnergy( bool b ) {

	m_bPredictEnergy = b;

	return PK_SUCCESS;
}




int CPKModel_XFlare::SetPredictStressTensor( bool b ) {

	#ifdef PK_XFLARE_STRESS

		m_bPredictStress = b;

	#else

		if (b) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetPredictStressTensor(): Error: Cannot predict stress tensor, PK_XFLARE_STRESS is not defined.\n\n" );
			return PK_ERR_NOT_SUPPORTED;
		} else
			m_bPredictStress = false;

	#endif

	return PK_SUCCESS;
}




int CPKModel_XFlare::SetEnergyOffset( double e0 ) {

	m_fReferenceEnergyOffset = e0;
	m_bReferenceEnergyOffsetSet = true;

	return PK_SUCCESS;
}




bool CPKModel_XFlare::IsEnergyOffsetSet() {

	return m_bReferenceEnergyOffsetSet;
}




static bool PairMatch( int za1, int zb1, int za2, int zb2 ) {

	return (((za1 == za2) && (zb1 == zb2)) || ((za1 == zb2) && (zb1 == za2)));
}




// Stress labels -(1/V) dE/d(strain) in the kernels' order xx, xy, xz, yy, yz, zz: positive under compression
static void StressTensorToLabels( const CPKMatrix3 & st, double f, CPKLAVectorD & labels ) {

	labels.Resize( 6 );

	// The model's tensor is symmetric
	labels( 0 ) = f * st( 0, 0 );
	labels( 1 ) = f * 0.5 * (st( 0, 1 ) + st( 1, 0 ));
	labels( 2 ) = f * 0.5 * (st( 0, 2 ) + st( 2, 0 ));
	labels( 3 ) = f * st( 1, 1 );
	labels( 4 ) = f * 0.5 * (st( 1, 2 ) + st( 2, 1 ));
	labels( 5 ) = f * st( 2, 2 );
}




// The symmetric tensor of the 6 values starting at v( i0 ), see StressTensorToLabels()
static CPKMatrix3 StressLabelsToTensor( const CPKLAVectorD & v, int i0, double f ) {

	CPKMatrix3 st;

	st( 0, 0 ) = f * v( i0 );
	st( 0, 1 ) = st( 1, 0 ) = f * v( i0 + 1 );
	st( 0, 2 ) = st( 2, 0 ) = f * v( i0 + 2 );
	st( 1, 1 ) = f * v( i0 + 3 );
	st( 1, 2 ) = st( 2, 1 ) = f * v( i0 + 4 );
	st( 2, 2 ) = f * v( i0 + 5 );

	return st;
}




int CPKModel_XFlare::InitializeModel() {

	int ret;

	if (m_IN.HostIsCP2k())
		m_IN.pkiprintf( "\nInitializing model...\n" );

	if ((ret = InitializeModel_Before()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error before model initialization (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	m_sModelName = "XFlare";


	if ((m_pPreviewSnapshot != NULL) && (m_pPreviewSnapshot->m_vaPositions.size() != 0)) {

		// We need that block before input file parsing, because during parsing, the descriptors
		// are already constructed, and they may need closest pair distances (e.g. for Agnesi basis).

		m_IN.pkiprintf( "\nPreview snapshot is available, computing species pair minimal distances...\n" );

		m_pPreviewSnapshot->ComputeClosestSpeciesDistance();

		if (m_IN.GetRestart() != 0)
			RestorePreviewClosestDistances();

		// Kept for the state file
		m_faClosestDistances.resize( m_SYS.m_iNSpecies * m_SYS.m_iNSpecies );
		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++)
			for (int zc=0;zc<m_SYS.m_iNSpecies;zc++)
				m_faClosestDistances[ zr*m_SYS.m_iNSpecies + zc ] = m_pPreviewSnapshot->m_faaClosestSpeciesDistance[ zr ][ zc ];

		m_IN.pkiprintf( "\n" );
		m_IN.pkiprintf( "    %-4s", "" );
		for (int zc=0;zc<m_SYS.m_iNSpecies;zc++)
			m_IN.pkiprintf( "%8s", m_SYS.m_saTypes[ zc ].c_str() );
		m_IN.pkiprintf( "\n" );

		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {
			m_IN.pkiprintf( "    %-4s", m_SYS.m_saTypes[ zr ].c_str() );
			for (int zc=0;zc<m_SYS.m_iNSpecies;zc++)
				m_IN.pkiprintf( "%8.3f", m_pPreviewSnapshot->m_faaClosestSpeciesDistance[ zr ][ zc ] );
			m_IN.pkiprintf( "\n" );
		}

		m_IN.pkiprintf( "\n" );
	}



	if ((ret = Parse_Input()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Could not parse the model parameters (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		// The model is not marked as initialized, so ReleaseModel() would not free what Parse_Input() created
		FreeModelData();
		return ret;
	}


	// The model works in units of m_fUnitFactor * kJ/mol, so the noises are converted to them
	m_pImpl->m_pSGPModel = new CXF_SparseGP(
		m_IN,
		m_pImpl->m_oaKernels,
		m_pImpl->m_oaDescriptors,
		m_fNoiseEnergy * GetAtomCount() * m_fUnitFactor, // Energy noise of the frame
		m_fNoiseForce * m_fUnitFactor,                   // Force noise
		m_fNoiseStress * m_fUnitFactor                   // Stress noise
	);

	m_pImpl->m_pSGPModel->m_CUR_seq_scores = m_bCURSeqScores;
	m_pImpl->m_pSGPModel->m_CUR_method = m_iCURMethod;
	m_pImpl->m_pSGPModel->m_CUR_buffer_threshold = m_iaCURBuffer;
	m_pImpl->m_pSGPModel->m_avg_env_per_type = m_iaAvgEnvPerType;
	m_pImpl->m_pSGPModel->m_min_env_per_type = m_iaMinEnvPerType;
	m_pImpl->m_pSGPModel->m_frame_cap = m_iFrameCap;
	m_pImpl->m_pSGPModel->m_frame_buffer = m_iFrameBuffer;
	m_pImpl->m_pSGPModel->m_frame_cap_method = m_iFrameCapMethod;
	m_pImpl->m_pSGPModel->m_frame_cap_root = m_iFrameCapRoot;
	m_pImpl->m_pSGPModel->m_counts_per_type = GetSystem()->m_iaTypeCount;
	m_pImpl->m_pSGPModel->m_type_names = GetSystem()->m_saTypes;

	m_pImpl->m_pSGPModel->m_bBranchLoadFast     = m_bBranchLoadFast;
	m_pImpl->m_pSGPModel->m_bBranchPredMeanFast = m_bBranchPredMeanFast;
	m_pImpl->m_pSGPModel->m_bBranchPredVarFast  = m_bBranchPredVarFast;
	m_pImpl->m_pSGPModel->m_bBranchTrainFast    = m_bBranchTrainFast;

	m_bRestartStarted = false; // prokyon.restart is started on the first write
	m_bStateStarted = false; // prokyon.state is started on the first write
	m_bStateOutdated = false;
	m_bArchiveStarted = false; // structures.xyz is started on the first write
	m_bClustersStarted = false; // clusters.xyz is started on the first write
	m_sArchiveUnitLast.clear(); // Set from the state file on a restart

	m_sRestartFileName = m_IN.GetRestartFileName();
	m_sStateFileName = m_IN.GetOutputFileName( "prokyon.state" );
	m_sArchiveFileName = m_IN.GetOutputFileName( "structures.xyz" );
	m_sClustersFileName = m_IN.GetOutputFileName( "clusters.xyz" );


	if (m_bWriteStatisticsFile) {

		m_sStatisticsFileName = m_IN.GetOutputFileName( "prokyon-statistics.csv" );

		m_pStatisticsFile = OpenFileWrite( m_sStatisticsFileName.c_str() );

		// Step ID, Mode, and timings
		fprintf( m_pStatisticsFile, "%6s;  %4s;  %9s;  %9s;  %9s",
			"# Step", "Mode", "t_Load", "t_Predict", "t_Train" );

		// Max. local uncertainty per kernel
		for (int z=0;z<KernelCount();z++) {
			char buf[32];
			sprintf( buf, "K%d_Local", z+1 );
			fprintf( m_pStatisticsFile, ";  %10s", buf );
		}

		// Force and energy deviations
		fprintf( m_pStatisticsFile, ";  %12s;  %12s;  %12s;  %12s",
			"FrcErr_MAE", "FrcErr_RMSE", "FrcErr_Max", "EnerErr" );

		// Total ZBL Energy
		if (m_bZBLRepulsion)
			fprintf( m_pStatisticsFile, ";  %12s", "ZBL_Energy" );

		// Max memory in GiB
		#ifdef PK_MEMLOG
			fprintf( m_pStatisticsFile, ";  %9s", "Max_Mem" );
		#endif

		// Reference structure count
		fprintf( m_pStatisticsFile, ";  %6s", "n_Ref" );

		// Environment count per kernel and species
		for (int z=0;z<KernelCount();z++) {
			for (int z2=0;z2<m_SYS.m_iNSpecies;z2++) {
				const std::string buf = pk_string_format( "K%d_%s", z+1, m_SYS.m_saTypes[ z2 ].c_str() );
				fprintf( m_pStatisticsFile, ";  %5s", buf.c_str() );
			}
		}

		fprintf( m_pStatisticsFile, "\n" );

		fflush( m_pStatisticsFile );
	}


	// The scaled_local selectors keep the current frame plus ref_history past ones
	m_oaHistoryFrames.SetDepth( m_iHistoryRef + 1 );
	m_oaHistoryFrames.Clear();

	
	if (m_bZBLRepulsion) {

		m_IN.pkiprintf( PK_COL_WHITE, "\n>>>> Ziegler-Biersack-Littmark (ZBL) Repulsion Potential Setup >>>>\n\n" );

		// Species that are not elements get Z = 0, the non-interacting dummy of the engine
		std::vector<int> zbl_ord( m_SYS.m_iaTypeOrd );

		for (int za=0;za<m_SYS.m_iNSpecies;za++)
			if (zbl_ord[ za ] < 0)
				zbl_ord[ za ] = 0;

		if (m_SYS.m_bUnknownElements) {
			m_IN.pkiprintf_warn( "Warning: Some species have unknown ordinal number, can't compute ZBL forces for those.\n" );
			m_IN.pkiprintf_warn( "    Species without ZBL:" );
			for (int za=0;za<m_SYS.m_iNSpecies;za++)
				if (zbl_ord[ za ] == 0)
					m_IN.pkiprintf_warn( " %s", m_SYS.m_saTypes[ za ].c_str() );
			m_IN.pkiprintf_warn( "\n\n" );
		}

		m_IN.pkiprintf( "  Using alpha = %f\n", m_fZBLAlpha );

		CPKLAMatrixD bondlenmatrix( m_IN, m_SYS.m_iNSpecies, m_SYS.m_iNSpecies );

		for (int za=0;za<m_SYS.m_iNSpecies;za++) {

			for (int zb=0;zb<m_SYS.m_iNSpecies;zb++) {

				const int ZA = zbl_ord[ za ];
				const int ZB = zbl_ord[ zb ];

				if ((ZA == 0) || (ZB == 0)) { // Not used by the engine
					bondlenmatrix( za, zb ) = 0.0;
					continue;
				}

				const double rA = cordero_covalent_radius( ZA );
				const double rB = cordero_covalent_radius( ZB );

				// Here we need to do some special cases, such as C-C triple bonds and C-O double bonds.
				// Covalent radii only capture single bonds... So with higher bond orders, we would be
				// already in the extremely repulsive range.

				double crsum = rA + rB;
				
				if (PairMatch( ZA, ZB, 6, 6 )) // C-C
					crsum = 1.2; // C-C triple bond, instead of 1.52
				else if (PairMatch( ZA, ZB, 6, 8 )) // C-O
					crsum = 1.22; // C-O double bond, instead of 1.42
				else if (PairMatch( ZA, ZB, 6, 7 )) // C-N
					crsum = 1.15; // C-N triple bond, instead of 1.47
				
				bondlenmatrix( za, zb ) = crsum;
			}
		}

		// Still without alpha distance scaling factor here

		m_IN.pkiprintf( "\n  Shortest bond length matrix (tabulated, not system dependent):\n\n" );

		m_IN.pkiprintf( "    %-4s", "" );
		for (int zc=0;zc<m_SYS.m_iNSpecies;zc++)
			m_IN.pkiprintf( "%8s", m_SYS.m_saTypes[ zc ].c_str() );
		m_IN.pkiprintf( "\n" );

		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {
			m_IN.pkiprintf( "    %-4s", m_SYS.m_saTypes[ zr ].c_str() );
			for (int zc=0;zc<m_SYS.m_iNSpecies;zc++) {
				if ((zbl_ord[ zr ] == 0) || (zbl_ord[ zc ] == 0))
					m_IN.pkiprintf( "%8s", "-" );
				else
					m_IN.pkiprintf( "%8.3f", bondlenmatrix( zr, zc ) );
			}
			m_IN.pkiprintf( "\n" );
		}


		if ((m_pPreviewSnapshot != NULL) && (m_pPreviewSnapshot->m_faaClosestSpeciesDistance.size() != 0)) {

			// Lowest adapted bond length relative to the tabulated one: overlapping atoms or close contacts
			// in the first frame must not switch ZBL off for the pair
			constexpr double bondlen_floor = 0.8;

			m_IN.pkiprintf( "\n  Adapting bond lengths to first frame...\n" );
			for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {
				for (int zc=zr;zc<m_SYS.m_iNSpecies;zc++) {
					const double dist = m_pPreviewSnapshot->m_faaClosestSpeciesDistance[ zr ][ zc ];
					if ((dist > 0.0) && (dist < bondlenmatrix( zr, zc ))) {
						const double minlen = bondlen_floor * bondlenmatrix( zr, zc );
						double newlen = dist;
						if (dist < minlen) {
							m_IN.pkiprintf_warn( "    Warning: The closest %s - %s distance %.3f in the preview snapshot is below %.1f times the tabulated bond length, using %.3f.\n",
								m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str(), dist, bondlen_floor, minlen );
							newlen = minlen;
						}
						m_IN.pkiprintf( "    %2s - %-2s bond length was reduced to %.3f based on preview snapshot\n",
							m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str(), newlen );
						bondlenmatrix( zr, zc ) = newlen;
						bondlenmatrix( zc, zr ) = newlen;
					}
				}
			}
		}


		// Custom override for ZBL bond lengths from input file.
		// Before alpha, like the tabulated and adapted bond lengths.
		if (m_mZBLManualBondLengths.GetRows() != 0) {

			int ti = 0;

			for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {
				for (int zc=zr;zc<m_SYS.m_iNSpecies;zc++) {
					if (m_mZBLManualBondLengths( zr, zc ) >= 0) {
						if ((zbl_ord[ zr ] == 0) || (zbl_ord[ zc ] == 0)) {
							m_IN.pkiprintf_warn( "    Warning: The ZBL bond length of %s - %s in the input is ignored, %s has no ZBL.\n",
								m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str(),
								m_SYS.m_saTypes[ (zbl_ord[ zr ] == 0) ? zr : zc ].c_str() );
							continue;
						}
						// Values of < 0 mean no override (auto).
						// Values of = 0 switch this pair off.
						bondlenmatrix( zr, zc ) = m_mZBLManualBondLengths( zr, zc );
						bondlenmatrix( zc, zr ) = m_mZBLManualBondLengths( zr, zc );
						ti++;
						// The first frame's closest distance is in ZBL range
						const double cut = bondlenmatrix( zr, zc ) * m_fZBLAlpha;
						if ((cut > 0) && (m_pPreviewSnapshot != NULL) && (m_pPreviewSnapshot->m_faaClosestSpeciesDistance.size() != 0)) {
							const double dist = m_pPreviewSnapshot->m_faaClosestSpeciesDistance[ zr ][ zc ];
							if ((dist > 0.0) && (dist < cut))
								m_IN.pkiprintf_warn( "    Warning: The %s - %s ZBL cutoff %.3f from the input is above the closest %s - %s distance %.3f in the first frame, ZBL acts on that pair.\n",
									m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str(), cut,
									m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str(), dist );
						}
					}
				}
			}

			if (ti > 0) {
				m_IN.pkiprintf( "\n" );
				m_IN.pkiprintf( "\n  Manual override of %d ZBL matrix components.\n\n", ti );
				m_IN.pkiprintf( "  Shortest bond length matrix after override:\n\n" );
				m_IN.pkiprintf( "    %-4s", "" );
				for (int zc=0;zc<m_SYS.m_iNSpecies;zc++)
					m_IN.pkiprintf( "%8s", m_SYS.m_saTypes[ zc ].c_str() );
				m_IN.pkiprintf( "\n" );

				for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {
					m_IN.pkiprintf( "    %-4s", m_SYS.m_saTypes[ zr ].c_str() );
					for (int zc=0;zc<m_SYS.m_iNSpecies;zc++) {
						if (bondlenmatrix( zr, zc ) <= 0) // Entries <= 0 mean no repulsion
							m_IN.pkiprintf( "%8s", "-" );
						else
							m_IN.pkiprintf( "%8.3f", bondlenmatrix( zr, zc ) );
					}
					m_IN.pkiprintf( "\n" );
				}
			}
		}


		// Kept for the state file: a restart uses these instead of adapting to its own first frame
		m_faZBLBondLengths.resize( m_SYS.m_iNSpecies * m_SYS.m_iNSpecies );
		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++)
			for (int zc=0;zc<m_SYS.m_iNSpecies;zc++)
				m_faZBLBondLengths[ zr*m_SYS.m_iNSpecies + zc ] = bondlenmatrix( zr, zc );

		// Apply alpha distance scaling factor
		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++)
			for (int zc=0;zc<m_SYS.m_iNSpecies;zc++)
				bondlenmatrix( zr, zc ) *= m_fZBLAlpha;

		PrintZBLCutoffs();

		m_SYS.m_pZBLEngine = new CPKZBLPotential(
			m_IN,
			m_SYS.m_iaType,
			zbl_ord,
			bondlenmatrix,
			1.0e6, // The highest ZBL energy [kJ mol^-1] which we allow before we cap a pair
			5
		);


		m_IN.pkiprintf( PK_COL_WHITE, "\n<<<< Ziegler-Biersack-Littmark (ZBL) Repulsion Potential Setup <<<<\n\n" );
	}


	if (m_bCUR)
		PrintCURTypeCaps();


	// Before the restart, so that a memory limit that is too small stops at once

	m_IN.pkiprintf( PK_COL_WHITE, "\n>>>> Memory and Reference Frames >>>>\n\n" );

	// Get installed physical system memory in bytes (0 = unknown)
	const double temp_system_ram_installed = get_total_physical_memory_bytes();

	if (temp_system_ram_installed > 0.0)
		m_IN.pkiprintf( "  The system has %s of installed memory.\n", FormatBytes( temp_system_ram_installed ).c_str() );
	else
		m_IN.pkiprintf( "  The installed memory of the system is unknown.\n" );

	const double max_memory = m_IN.GetMaxMemory();

	// Only needed for the memory estimate; NULL without a usable preview snapshot
	CXF_Structure *ppreview = BuildPreviewStructure();

	if (m_iFrameCap == -1) { // No frame cap specified

		if (max_memory > 0.0) { // Memory cap specified

			m_IN.pkiprintf( "  A memory limit of %s was set by the user.\n", FormatBytes( max_memory*1024.0*1024.0*1024.0 ).c_str() );

			if ((temp_system_ram_installed > 0.0) && (max_memory*1024.0*1024.0*1024.0 > 0.75*temp_system_ram_installed))
				m_IN.pkiprintf_warn( "\n  Warning: This is more than 75%% of the machine's installed memory.\n\n" );

			if (ppreview == NULL) {
				m_IN.pkiprintf_err( "\n  Error: Cannot derive reference frame limit from memory limit - no preview frame loaded.\n\n" );
				FreeModelData();
				return PK_ERR_INVALID_CALL;
			}

			m_iFrameCap = FrameCapFromMemory( ppreview, max_memory );

			if (m_iFrameCap < 2) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: max_memory = %g GiB is too small: %d reference frames (frame_cap = 2 + frame_buffer = %d) need about %.1f GiB.\n\n",
					max_memory, 2 + m_iFrameBuffer, m_iFrameBuffer, EstimateMaxMemory( ppreview, 2 + m_iFrameBuffer )/1024.0/1024.0/1024.0 );
				delete ppreview;
				FreeModelData();
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			m_IN.pkiprintf( "  --> Resulting reference frame limit is %d.\n", m_iFrameCap );

			if (m_iFrameCap < 50)
				m_IN.pkiprintf_warn( "\n  Warning: This is most likely too small. Allow more memory, or reduce nenvs_avg, nbas_rad or lmax.\n\n" );

		} else { // No memory cap specified

			m_IN.pkiprintf( "  Neither memory limit nor frame limit was set by the user.\n" );

			if (GetAtomCount() <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"frame_cap\" = -1 needs the atom count, but the system has %d atoms.\n\n",
					GetAtomCount() );
				delete ppreview;
				FreeModelData();
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			if (ppreview == NULL) {
				m_IN.pkiprintf_err( "\n  Error: Cannot derive reference frame limit - no preview frame loaded.\n\n" );
				FreeModelData();
				return PK_ERR_INVALID_CALL;
			}

			// About 200,000 atoms in all kept frames, e.g. 400 frames of 500 atoms
			const int total_atom_count = 200000;
			const int atom_frame_cap = std::max( 2, total_atom_count / GetAtomCount() );

			if (temp_system_ram_installed > 0.0) {

				// At least 2, as 0 means no cap
				m_iFrameCap = std::max( 2, FrameCapFromMemory( ppreview, 0.75*temp_system_ram_installed/1024.0/1024.0/1024.0 ) );

				m_IN.pkiprintf( "  Using 75%% of the installed memory would allow for %d reference frames.\n", m_iFrameCap );

				if (atom_frame_cap < m_iFrameCap) {
					m_iFrameCap = atom_frame_cap;
					m_IN.pkiprintf( "  --> Using %d as reference frame limit instead (about 200,000 atoms in total).\n", m_iFrameCap );
					const double tmp_mem = EstimateMaxMemory( ppreview, m_iFrameCap + m_iFrameBuffer );
					m_IN.pkiprintf( "  That corresponds to a maximum memory consumption of %s.\n", FormatBytes( tmp_mem ).c_str() );
				} else {
					m_IN.pkiprintf( "  --> Taking this value as reference frame limit.\n" );

					if (m_iFrameCap < 50)
						m_IN.pkiprintf_warn( "\n  Warning: This is most likely too small. Allow more memory, or reduce nenvs_avg, nbas_rad or lmax.\n\n" );
				}

			} else {
				m_iFrameCap = atom_frame_cap;
				m_IN.pkiprintf( "  --> Using %d as a reference frame limit, based on %d atoms per frame.\n", m_iFrameCap, GetAtomCount() );
			}
		}

	} else { // Frame cap specified

		if (m_iFrameCap == 0)
			m_IN.pkiprintf( "  The reference frame limit was switched off by the user.\n" );
		else {

			m_IN.pkiprintf( "  A reference frame limit of %d was set by the user.\n", m_iFrameCap );

			if (ppreview != NULL) {

				const double tmp_mem = EstimateMaxMemory( ppreview, m_iFrameCap + m_iFrameBuffer );

				m_IN.pkiprintf( "  That corresponds to a maximum memory consumption of %s.\n", FormatBytes( tmp_mem ).c_str() );

				if ((temp_system_ram_installed > 0.0) && (tmp_mem > 0.75*temp_system_ram_installed))
					m_IN.pkiprintf_warn( "\n  Warning: This is more than 75%% of the machine's installed memory.\n\n" );

			} else
				m_IN.pkiprintf_warn( "\n  Warning: Cannot estimate max memory consumption - no preview frame loaded.\n\n" );
		}

		if (max_memory > 0.0)
			m_IN.pkiprintf_warn( "\n  Warning: A memory limit of %s was also set, but this is ignored (frame limit precedes).\n\n",
				FormatBytes( max_memory*1024.0*1024.0*1024.0 ).c_str() );
	}

	delete ppreview;

	// The sparse GP was set up before the automatic cap was known
	m_pImpl->m_pSGPModel->m_frame_cap = m_iFrameCap;

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<< Memory and Reference Frames <<<<\n\n" );


	if (m_IN.GetRestart() != 0) {
		if ((ret = ReadRestartFile()) != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Could not read restart file (%s).\n\n",
				PK_GetErrorIDString( ret ) );
			FreeModelData();
			return ret;
		}
	}


	// After the restart, which may restore the bond lengths of the earlier run
	if (m_bZBLRepulsion && m_bZBLExportPotential) {

		constexpr int resolution = 500;

		std::vector<std::vector<std::vector<std::pair<double,double>>>> aapot;

		aapot.resize( m_SYS.m_iNSpecies );
		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++)
			aapot[ zr ].resize( m_SYS.m_iNSpecies );

		const double rcutmax = m_SYS.m_pZBLEngine->GetMaxCutoff();

		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++)
			for (int zc=zr;zc<m_SYS.m_iNSpecies;zc++)
				aapot[ zr ][ zc ] = m_SYS.m_pZBLEngine->ExportPotentialGrid(
					zr, zc, 0.1, rcutmax + 1.0, resolution );

		FILE *a = OpenFileWrite( "zbl-potential.csv" );

		fprintf( a, "#Distance" );
		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++)
			for (int zc=zr;zc<m_SYS.m_iNSpecies;zc++)
				fprintf( a, "; Pair %s-%s", m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str() );
		fprintf( a, "\n" );

		for (int i=0;i<resolution;i++) {
			fprintf( a, "%10.7f", aapot[ 0 ][ 0 ][ i ].first );
			for (int zr=0;zr<m_SYS.m_iNSpecies;zr++)
				for (int zc=zr;zc<m_SYS.m_iNSpecies;zc++)
					fprintf( a, "; %.10E", aapot[ zr ][ zc ][ i ].second );
			fprintf( a, "\n" );
		}

		fclose( a );
	}


	//////////////////////////////////


	if ((ret = InitializeModel_After()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error after model initialization (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		FreeModelData();
		return ret;
	}


	if (m_IN.HostIsCP2k())
		m_IN.pkiprintf( "Model initialized successfully.\n\n" );

	return PK_SUCCESS;
}




int CPKModel_XFlare::ReleaseModel() {

	int ret;

	if (!m_bModelInitialized)
		return PK_SUCCESS;

	// The snapshot counter and the trigger sum of the ML steps after the last reference step
	if (m_bStateOutdated && (WriteStateFile() != PK_SUCCESS))
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReleaseModel(): Error: Could not write the state file, a restart continues from the last reference step.\n\n" );

	if (m_IN.HostIsCP2k() && (m_iRunStepsML + m_iRunStepsRef > 0))
		m_IN.pkiprintf( "\nSteps in this run: %d (%d ML, %d reference)\n",
			m_iRunStepsML + m_iRunStepsRef, m_iRunStepsML, m_iRunStepsRef );

	if ((ret = ReleaseModel_Before()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReleaseModel(): Error before model release (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	// The statistics of the last step
	FinishSnapshot();

	FreeModelData();

	if ((ret = ReleaseModel_After()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReleaseModel(): Error after model release (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




void CPKModel_XFlare::FreeModelData() {

	int z;

	for (z=0;z<KernelCount();z++)
		delete m_pImpl->m_oaKernels[ z ];
	m_pImpl->m_oaKernels.clear();

	for (z=0;z<(int)m_pImpl->m_oaDescriptors.size();z++)
		delete m_pImpl->m_oaDescriptors[ z ];
	m_pImpl->m_oaDescriptors.clear();

	// The instance's current snapshot is handed back to the instance, which frees it
	for (z=0;z<(int)m_oaTrainingStructures.size();z++) {
		if (m_oaTrainingStructures[ z ] == m_IN.GetCurrentSnapshot())
			m_oaTrainingStructures[ z ]->m_bSnapshotKeptForTraining = false;
		else
			delete m_oaTrainingStructures[ z ];
	}
	m_oaTrainingStructures.clear();

	// The vector only holds the pointers, the selectors themselves must be deleted
	for (z=0;z<(int)m_oaSelectors.size();z++)
		delete m_oaSelectors[ z ];
	m_oaSelectors.clear();

	if (m_pTrigger != NULL) {
		delete m_pTrigger;
		m_pTrigger = NULL;
	}

	// Not the destructor: the model may be initialized again, and Parse_Input() appends to these vectors
	m_faThresholdEnv.clear();
	m_iaMaxNEnvs.clear();
	m_iaCURBuffer.clear();
	m_iaAvgEnvPerType.clear();
	m_iaMinEnvPerType.clear();
	m_oaKernelFingerprints.clear();

	if (m_pImpl->m_pSGPModel != NULL) {
		delete m_pImpl->m_pSGPModel;
		m_pImpl->m_pSGPModel = NULL;
	}

	if (m_pStatisticsFile != NULL) {
		fclose( m_pStatisticsFile );
		m_pStatisticsFile = NULL;
	}
}




int CPKModel_XFlare::SetModelInputSection( CPKDatabaseSection *ps ) {

	m_pDBModelSection = ps;

	return PK_SUCCESS;
}




/******************************************************************************************************
****    Miscellaneous    ******************************************************************************
******************************************************************************************************/




CPKSnapshot_XFlare* CPKModel_XFlare::CreateSnapshot() {

	CPKSnapshot_XFlare *ps = new CPKSnapshot_XFlare( m_SYS );

	return ps;
}




/******************************************************************************************************
****    Querying Model Statistics    ******************************************************************
******************************************************************************************************/




int CPKModel_XFlare::QueryModelStatus_Int( const char *s, int idx, int & result ) {

	UNUSED(idx);

	int z;


	if (strcmp_nocase( s, "Kernel_Count" ) == 0) {

		result = KernelCount();

	} else if (strcmp_nocase( s, "HypOptCount" ) == 0) {

		// Hyperparameter optimizations performed so far
		result = 0;
		for (z=0;z<(int)m_iaOptimizeHyps.size();z++)
			if (m_iaOptimizeHyps[ z ] <= m_iRefSteps)
				result++;

	} else if (strcmp_nocase( s, "Species_Count" ) == 0) {

		result = SpeciesCount();

	} else if (strcmp_nocase( s, "Frame_Count" ) == 0) {

		// Training structures including restored ones, 0 for a model without data
		result = (m_pImpl->m_pSGPModel != NULL) ? GetNumRefStructs() : 0;

	} else if (strcmp_nocase( s, "Stress_Label_Count" ) == 0) {

		// 6 per trained frame with a stress tensor
		result = (m_pImpl->m_pSGPModel != NULL) ? m_pImpl->m_pSGPModel->m_n_stress_labels : 0;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_Int(): Error: Status integer \"%s\" is unknown.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::QueryModelStatus_Real( const char *s, int idx, double & result ) {

	UNUSED(idx);


	if (strcmp_nocase( s, "t_load" ) == 0) {

		result = m_fLast_t_load;

	} else if (strcmp_nocase( s, "t_predict" ) == 0) {

		result = m_fLast_t_predict;

	} else if (strcmp_nocase( s, "t_train" ) == 0) {

		result = m_fLast_t_train;

	} else if (strcmp_nocase( s, "memory_max" ) == 0) {

		#ifdef PK_MEMLOG
			result = (double)m_IN.m_MemLog.GetTotalMax();
		#else
			result = -1.0;
		#endif

	} else if (strcmp_nocase( s, "unc_maxloc" ) == 0) {

		result = m_fLast_unc_maxloc;

	} else if (strcmp_nocase( s, "err_mae" ) == 0) {

		result = m_fLast_err_mae;

	} else if (strcmp_nocase( s, "err_rmse" ) == 0) {

		result = m_fLast_err_rmse;

	} else if (strcmp_nocase( s, "err_max" ) == 0) {

		result = m_fLast_err_max;

	} else if (strcmp_nocase( s, "err_rmse_s" ) == 0) {

		// Stress errors in kJ mol^-1 Angstrom^-3; -1 if the last reference step had none
		result = m_fLast_err_rmse_s;

	} else if (strcmp_nocase( s, "err_delta_p" ) == 0) {

		// Signed, so only valid if err_rmse_s is not -1
		result = m_fLast_err_delta_p;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_Real(): Error: Status real \"%s\" is unknown.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::QueryModelStatus_String( const char *s, int idx, std::string & result ) {

	UNUSED(idx);


	if (strcmp_nocase( s, "Model_Name" ) == 0) {

		result = m_sModelName;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_String(): Error: Status string \"%s\" is unknown.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::QueryModelStatus_IntArray( const char *s, int idx, std::vector<int> & ia ) {

	UNUSED(idx);

	int z, z2;


	if (strcmp_nocase( s, "Env_Count" ) == 0) {

		if (idx < 0) { // idx < 0: Sum over all kernels

			ia.resize( SpeciesCount() );

			for (z=0;z<SpeciesCount();z++)
				ia[ z ] = 0;

			for (z=0;z<KernelCount();z++) {

				std::vector<int> tia;

				GetNumEnvironmentsBySpecies( tia, z );

				for (z2=0;z2<SpeciesCount();z2++)
					ia[ z2 ] += tia[ z2 ];
			}

		} else { // Only for specific kernel "idx"

			if (idx >= KernelCount()) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_IntArray(): Error: Kernel index %d out of range (0 .. %d).\n\n",
					idx, KernelCount()-1 );
				return PK_ERR_INVALID_PARAMETER;
			}

			GetNumEnvironmentsBySpecies( ia, idx );
		}

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_IntArray(): Error: Status integer array \"%s\" is unknown.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::QueryModelStatus_StringArray( const char *s, int idx, std::vector<std::string> & sa ) {

	UNUSED(idx);

	int z;


	if (strcmp_nocase( s, "Species_Labels" ) == 0) {

		sa.resize( SpeciesCount() );

		for (z=0;z<SpeciesCount();z++)
			sa[ z ] = m_IN.GetSystem()->m_saTypes[ z ];

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_StringArray(): Error: Status string array \"%s\" is unknown.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::KernelCount() const {

	return (int)m_pImpl->m_oaKernels.size();
}




int CPKModel_XFlare::AtomCount() const {

	return GetSystem()->m_iAtomCount;
}




int CPKModel_XFlare::SpeciesCount() const {

	return m_IN.GetSystem()->m_iNSpecies;
}




void CPKModel_XFlare::FinishSnapshot() {

	// Before loading new frame, print statistics of last frame
	// No row for a snapshot that was neither predicted nor calculated by the host

	if ((m_pStatisticsFile != NULL) && (m_pCurrentSnapshot != NULL) &&
		(m_pCurrentSnapshot != m_pPreviewSnapshot) &&
		(m_pCurrentSnapshot->m_bSnapshotPredicted || m_pCurrentSnapshot->m_bRefForcesSet)) {

		CPKSnapshot_XFlare *pfs2 = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

		// Step ID, Mode, and timings
		fprintf( m_pStatisticsFile, "%6d;  %4s;  %9.5f;  %9.5f;  %9.5f",
			pfs2->GetStepNumber(),
			pfs2->m_bRefForcesSet?"REF":"ML",
			m_fLast_t_load,
			m_fLast_t_predict,
			pfs2->m_bRefForcesSet?m_fLast_t_train:0.0
		);

		// Max. local uncertainty per kernel
		for (int z=0;z<KernelCount();z++) {
			if (((int)pfs2->m_faaLoc.size() > z) && (pfs2->m_faaLoc[ z ].size() != 0)) {
				double tf=0.0;
				for (int z2=0;z2<m_SYS.GetAtomCount();z2++)
					if (pfs2->m_faaLoc[ z ][ z2 ] > tf)
						tf = pfs2->m_faaLoc[ z ][ z2 ];
				fprintf( m_pStatisticsFile, ";  %10.8f", tf );
			} else
				fprintf( m_pStatisticsFile, ";  %10s", "" );
		}

		// Force and energy deviations
		// The errors are computed in the training, so without it they are from an earlier step
		const bool have_err = pfs2->m_bSnapshotKeptForTraining && (m_fLast_err_mae != -1.0);

		if (!have_err) // Either no prediction or no reference
			fprintf( m_pStatisticsFile, ";  %12s;  %12s;  %12s", "", "", "" );
		else
			fprintf( m_pStatisticsFile, ";  %12.6f;  %12.6f;  %12.6f",
				m_fLast_err_mae,
				m_fLast_err_rmse,
				m_fLast_err_max
			);

		// The host may not send a reference energy
		if (!have_err || !m_bPredictEnergy || !pfs2->m_bRefEnergySet)
			fprintf( m_pStatisticsFile, ";  %12s", "" );
		else
			fprintf( m_pStatisticsFile, ";  %12.6f",
				(pfs2->m_fPredictedEnergy - pfs2->m_fReferenceEnergy) / AtomCount() );

		// Total ZBL Energy
		if (m_bZBLRepulsion)
			fprintf( m_pStatisticsFile, ";  %12.3f",
				pfs2->m_fZBLEnergy );

		// Max memory in GiB
		#ifdef PK_MEMLOG
			fprintf( m_pStatisticsFile, ";  %9.3f",
				m_IN.m_MemLog.GetTotalMax()/1024.0/1024.0/1024.0 );
		#endif

		// Reference structure count
		fprintf( m_pStatisticsFile, ";  %6d",
			GetNumRefStructs() );

		// Environment count per kernel and species
		for (int z=0;z<KernelCount();z++) {
			std::vector<int> ia;
			GetNumEnvironmentsBySpecies( ia, z );
			for (int z2=0;z2<(int)ia.size();z2++)
				fprintf( m_pStatisticsFile, ";  %5d", ia[ z2 ] );
		}

		fprintf( m_pStatisticsFile, "\n" );

		fflush( m_pStatisticsFile );
	}

	m_pCurrentSnapshot = NULL;
}




int CPKModel_XFlare::LoadSnapshot( CPKSnapshot *s ) {

	if (!m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::LoadSnapshot(): Error: The model is not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pImpl->m_pSGPModel == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::LoadSnapshot(): Internal Error: m_pSGPModel == NULL. This should never happen.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	const double t0 = PKGetTime();

	m_fLast_t_load = 0;
	m_fLast_t_predict = 0;
	m_fLast_t_train = 0;

	m_fLast_est_rmse = -1.0;

	m_pCurrentSnapshot = s;

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	if (m_bZBLRepulsion) {

		// Compute the actual ZBL forces
		if (!pfs->ComputeZBLForces( true ))
			m_IN.pkiprintf_warn( "\nCPKModel_XFlare::LoadSnapshot(): Warning while computing ZBL forces.\n\n" );
	}

	CXF_Structure *str;

	if (GetSystem()->IsPeriodic())
		str = new CXF_Structure(
			m_IN,
			pfs->m_mCell,
			GetSystem()->m_iaType,
			pfs->m_vaPositions,
			m_fMaxCutoff,
			m_pImpl->m_oaDescriptors,
			m_bWriteClusters
		);
	else
		str = new CXF_Structure(
			m_IN,
			GetSystem()->m_iaType,
			pfs->m_vaPositions,
			m_fMaxCutoff,
			m_pImpl->m_oaDescriptors,
			m_bWriteClusters
		);

	pfs->m_pStructure = (void*)str;

	m_fLast_t_load = PKGetTime() - t0;

	return PK_SUCCESS;
}




void CPKModel_XFlare::PrintStepMessage( bool ml_step ) {

	if (!m_IN.HostIsCP2k())
		return;

	const CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	// Empty before the first training and with train = false
	const bool have_unc = !pfs->m_faaLoc.empty();

	if (ml_step) {

		if (!m_bLastStepML)
			m_IN.pkiprintf( "\n" );

		// Shorter words and 5 decimals with both values, to stay within 70 characters
		if (m_fLast_est_rmse >= 0.0)
			m_IN.pkiprintf( "Step %7d: ML, estimated force RMSE %6.2f, max uncertainty %.5f\n",
				pfs->GetStepNumber(), m_fLast_est_rmse, m_fLast_unc_maxloc );
		else if (have_unc)
			m_IN.pkiprintf( "Step %7d: ML, largest local uncertainty %f\n", pfs->GetStepNumber(), m_fLast_unc_maxloc );
		else
			m_IN.pkiprintf( "Step %7d: ML\n", pfs->GetStepNumber() );

	} else {

		m_IN.pkiprintf( "\nStep %7d: reference calculation needed\n", pfs->GetStepNumber() );

		if (have_unc)
			m_IN.pkiprintf( "Largest local uncertainty %f\n", m_fLast_unc_maxloc );
	}

	m_bLastStepML = ml_step;
}




int CPKModel_XFlare::ReceiveCanPredict( int & i ) {

	if (!m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReceiveCanPredict(): Error: The model is not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pImpl->m_pSGPModel == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReceiveCanPredict(): Internal Error: m_pSGPModel == NULL. This should never happen.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	const double t0 = PKGetTime();

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	if (!pfs->m_bSnapshotLoaded) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReceiveCanPredict(): Error: No snapshot is loaded.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	// No training structures yet: Can't predict anything
	if (m_oaTrainingStructures.size() == 0) {
		i = 0;
		pfs->m_iCanPredict = i;
		PrintStepMessage( false );
		return PK_SUCCESS;
	}

	if (!m_bTrain) {

		i = 1; // We enforce ML steps even if uncertain

		// No uncertainties needed, no trigger involved

	} else {

		// The trigger only needs uncertainties; the prediction itself follows in Predict()
		int ret = PredictUncertainties();

		if (ret != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReceiveCanPredict(): Error: Could not determine confidence (%s).\n\n",
				PK_GetErrorIDString( ret ) );
			return ret;
		}

		if (m_iRefSteps < m_iInitialRef) { // The first ref_initial steps are always reference steps

			i = 0;

		} else { // Decide via using the trigger class

			// Decision based on the trigger of the model, from the local uncertainty of every kernel

			if (m_pTrigger->DecideReferenceCalculation(
						&pfs->m_faaLoc,
						pfs->m_faSOR.empty() ? NULL : &pfs->m_faSOR,
						pfs->m_faDTC.empty() ? NULL : &pfs->m_faDTC
					))
				i = 0;
			else
				i = 1;

			m_fLast_est_rmse = m_pTrigger->GetEstimatedRMSE();
		}

		// A reference step writes the state itself
		if (i == 1)
			m_bStateOutdated = true;
	}

	pfs->m_iCanPredict = i;


	// Prediction has two parts (CanPredict and Predict)
	m_fLast_t_predict += PKGetTime() - t0;

	PrintStepMessage( i != 0 );

	return PK_SUCCESS;
}




int CPKModel_XFlare::Predict() {

	int z, ret;

	if (!m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Predict(): Error: The model is not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pImpl->m_pSGPModel == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Predict(): Internal Error: m_pSGPModel == NULL. This should never happen.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	PK_TIMER_START_1( XFLARE_ML_Predict );

	const double t0 = PKGetTime();

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	if (!pfs->m_bSnapshotLoaded) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Predict(): Error: No snapshot is loaded.\n\n" );
		PK_TIMER_STOP_1( XFLARE_ML_Predict );
		return PK_ERR_INVALID_CALL;
	}

	// No training structures yet: Can't predict anything
	if (m_oaTrainingStructures.size() == 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Predict(): Error: Cannot predict before any training.\n\n" );
		PK_TIMER_STOP_1( XFLARE_ML_Predict );
		return PK_ERR_INVALID_CALL;
	}

	if (pfs->m_bSnapshotPredicted) {
		if (m_IN.HostIsCP2k())
			m_IN.pkiprintf( "Step %7d: already predicted, reusing the earlier result\n", pfs->GetStepNumber() );
		PK_TIMER_STOP_1( XFLARE_ML_Predict );
		return PK_SUCCESS;
	}

	CXF_Structure *str = (CXF_Structure*)pfs->m_pStructure;


	// One kernel for the mean, SOR, DTC and, on a reference step, add_training_structure()

	#ifdef PK_NDP_FAST_BRANCH

		// The kernel matrix is kept only for the original mean.
		// On a reference step, add_training_structure() computes its own kernel when none is kept.
		if (!(m_pImpl->m_pSGPModel->m_bBranchPredMeanFast && CXF_FastPredContext::is_supported( *m_pImpl->m_pSGPModel )))
			m_pImpl->m_pSGPModel->keep_kernel_mat( *str );

	#else

		m_pImpl->m_pSGPModel->keep_kernel_mat( *str );

	#endif


	bool loc_unc_already_computed;

	if (m_bTrain) {

		ret = PredictUncertainties();

		if (ret != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Predict(): Error: Could not compute the uncertainties (%s).\n\n",
				PK_GetErrorIDString( ret ) );
			PK_TIMER_STOP_1( XFLARE_ML_Predict );
			return ret;
		}

		// When we are sure that we already computed the local uncertainties for this structure
		// directly before the call to predict_mean(), we can re-use some caches --> speedup
		loc_unc_already_computed = true;

	} else
		loc_unc_already_computed = false;


	m_pImpl->m_pSGPModel->predict_mean( *str, loc_unc_already_computed );


	if (m_bPredictEnergy) {
		if (m_bReferenceEnergyOffsetSet)
			pfs->m_fPredictedEnergy = (str->m_mean_efs( 0 ) / m_fUnitFactor) + m_fReferenceEnergyOffset;
		else
			pfs->m_fPredictedEnergy = str->m_mean_efs( 0 ) / m_fUnitFactor;
	}

	if (m_bPredictStress)
		pfs->m_mPredictedStressTensor = StressLabelsToTensor( str->m_mean_efs, 1 + 3 * AtomCount(), 1.0 / m_fUnitFactor );

	pfs->m_vaPredictedForces.resize( AtomCount() );

	for (z=0;z<AtomCount();z++) {
		pfs->m_vaPredictedForces[ z ][ 0 ] = str->m_mean_efs( z*3+1 ) / m_fUnitFactor;
		pfs->m_vaPredictedForces[ z ][ 1 ] = str->m_mean_efs( z*3+2 ) / m_fUnitFactor;
		pfs->m_vaPredictedForces[ z ][ 2 ] = str->m_mean_efs( z*3+3 ) / m_fUnitFactor;
	}


	if (m_bZBLRepulsion) {
		for (z=0;z<AtomCount();z++)
			pfs->m_vaPredictedForces[ z ] += pfs->m_vaZBLForces[ z ];
		if (m_bPredictEnergy)
			pfs->m_fPredictedEnergy += pfs->m_fZBLEnergy;
		if (m_bPredictStress)
			pfs->m_mPredictedStressTensor += pfs->m_mZBLVirial / str->m_volume;
	}


	// ML step: no training on this snapshot follows, so the kept kernel is no longer needed
	if (pfs->m_iCanPredict == 1)
		m_pImpl->m_pSGPModel->free_kernel_mat( *str );


	pfs->m_bSnapshotPredicted = true;

	// Prediction has two parts (CanPredict and Predict)
	m_fLast_t_predict += PKGetTime() - t0;

	// An ML step, not a prediction for the training on this snapshot
	if ((pfs->m_iCanPredict != 0) && !pfs->m_bRefForcesSet) {

		m_iRunStepsML++;

		// The host did not call ReceiveCanPredict(), so this step has no message yet
		if (pfs->m_iCanPredict == -1)
			PrintStepMessage( true );
	}

	PK_TIMER_STOP_1( XFLARE_ML_Predict );

	return PK_SUCCESS;
}




int CPKModel_XFlare::PredictUncertainties() {

	int z, z2;

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	CXF_Structure *str = (CXF_Structure*)pfs->m_pStructure;


	if (pfs->m_faaLoc.empty()) {

		m_pImpl->m_pSGPModel->predict_local_uncertainties( *str );

		const int n_kernel = KernelCount();

		pfs->m_faLoc.resize( AtomCount() );
		pfs->m_faaLoc.resize( n_kernel );
		for (z=0;z<n_kernel;z++)
			pfs->m_faaLoc[ z ].resize( AtomCount() );

		for (z=0;z<AtomCount();z++) {
			pfs->m_faLoc[ z ] = 0.0;
			for (z2=0;z2<n_kernel;z2++)
				pfs->m_faaLoc[ z2 ][ z ] = 0.0;
		}

		m_fLast_unc_maxloc = 0.0;

		// The local uncertainties are indexed by cluster (grouped by type), not by atom:
		// cluster cumulative_type_count[ s ] + i belongs to atom atom_indices[ s ][ i ]
		for (z2=0;z2<n_kernel;z2++) {

			const CXF_DescriptorValues & desc = str->m_descriptors[ z2 ];

			if (desc.m_n_clusters != str->m_local_uncertainties[ z2 ].GetDim()) {
				m_IN.pkiprintf_warn( "\nWarning: Cluster count mismatch for kernel %d (%d vs %d), skipping its local uncertainties.\n\n",
					z2 + 1, desc.m_n_clusters, str->m_local_uncertainties[ z2 ].GetDim() );
				continue;
			}

			for (int s = 0; s < desc.m_n_types; s++) {
				for (int i = 0; i < (int)desc.m_atom_indices[ s ].size(); i++) {

					const int a = desc.m_atom_indices[ s ][ i ];
					const double val = str->m_local_uncertainties[ z2 ]( desc.m_cumulative_type_count[ s ] + i );

					if (val > pfs->m_faLoc[ a ])
						pfs->m_faLoc[ a ] = val;
					if (val > pfs->m_faaLoc[ z2 ][ a ])
						pfs->m_faaLoc[ z2 ][ a ] = val;
					if (val > m_fLast_unc_maxloc)
						m_fLast_unc_maxloc = val;
				}
			}
		}
	}


	#ifdef PK_XFLARE_COMPUTE_SOR

		if (pfs->m_faSOR.empty()) { // SOR = "Subset of Regressors"

			m_pImpl->m_pSGPModel->keep_kernel_mat( *str );
			m_pImpl->m_pSGPModel->predict_SOR( *str );

			pfs->m_faSOR.resize( AtomCount() );

			// Read before predict_DTC() overwrites m_variance_efs
			// Std as per-component RMS, the convention of CalcAtomForceDeviation()
			for (z=0;z<AtomCount();z++)
				pfs->m_faSOR[ z ] = sqrt( ( str->m_variance_efs( z*3+1 ) + str->m_variance_efs( z*3+2 ) + str->m_variance_efs( z*3+3 ) ) / 3.0 ) / m_fUnitFactor;
		}

	#endif


	#ifdef PK_XFLARE_COMPUTE_DTC

		if (pfs->m_faDTC.empty()) { // DTC = "Deterministic Training Conditional"

			m_pImpl->m_pSGPModel->keep_kernel_mat( *str );
			m_pImpl->m_pSGPModel->predict_DTC( *str );

			pfs->m_faDTC.resize( AtomCount() );

			// Std as per-component RMS, the convention of CalcAtomForceDeviation()
			for (z=0;z<AtomCount();z++)
				pfs->m_faDTC[ z ] = sqrt( ( str->m_variance_efs( z*3+1 ) + str->m_variance_efs( z*3+2 ) + str->m_variance_efs( z*3+3 ) ) / 3.0 ) / m_fUnitFactor;
		}

	#endif

	return PK_SUCCESS;
}




int CPKModel_XFlare::TrainOnSnapshot() {

	int ret, z;

	if (!m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: The model is not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pImpl->m_pSGPModel == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Internal Error: m_pSGPModel == NULL. This should never happen.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_bTrain) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Training is switched off (train = false).\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	const double t0 = PKGetTime();

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	if (!pfs->m_bSnapshotLoaded) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: No snapshot loaded.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!pfs->m_bRefForcesSet) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Reference forces were not sent for this snapshot.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	// Starts the training block of the output here, as the CUR step may print lines before the summary
	if (m_IN.HostIsCP2k())
		m_IN.pkiprintf( "\nStep %7d: training\n", pfs->GetStepNumber() );

	m_bLastStepML = false;


	// When the energy offset was never set, set it according to the first trained frame (hosts send the energy after LoadSnapshot()).
	// This is important, as an offset value of zero will lead to huge energy numbers and numeric precision loss.

	if (m_bPredictEnergy && !m_bReferenceEnergyOffsetSet && pfs->m_bRefEnergySet) {

		// Simple heuristic, guessing 70 KJ mol^-1 average attractive interaction energy per atom
		SetEnergyOffset( pfs->m_fReferenceEnergy + 70.0*GetSystem()->GetAtomCount() );

		m_IN.pkiprintf( "Energy offset not set, using a value of %f kJ/mol\n", m_fReferenceEnergyOffset );
	}


	// Stays like this in the first frame, and without a predicted or reference stress tensor
	m_fLast_err_rmse_s  = -1.0;
	m_fLast_err_delta_p = 0.0;

	// Environments added in this step per kernel and species, before CUR discards any; only for the output
	std::vector<std::vector<int> > iaa_added( KernelCount(), std::vector<int>( GetSystem()->m_iNSpecies, 0 ) );

	if (m_oaTrainingStructures.size() == 0) {

		// In the first frame, there is no prediction yet, and therefore also no real force error...
		// The first structure contributes all its atom environments

		m_fLast_err_mae  = -1.0;
		m_fLast_err_rmse = -1.0;
		m_fLast_err_max  = -1.0;

		for (z=0;z<KernelCount();z++)
			iaa_added[ z ] = GetSystem()->m_iaTypeCount;

		ret = AddTrainingStructure( pfs, NULL );

		if (ret != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Could not add training structure (%s).\n\n",
				PK_GetErrorIDString( ret ) );
			return ret;
		}

	} else {

		// The host may train without calling ReceiveCanPredict() first, but the selectors need this frame's prediction
		// MB: This is something I would rather disallow in the interface, but we can keep that code for the moment.
		if (!pfs->m_bSnapshotPredicted) {
			ret = Predict();
			if (ret != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Could not predict the snapshot (%s).\n\n",
					PK_GetErrorIDString( ret ) );
				return ret;
			}
		}

		pfs->CalcForceDeviation( m_fLast_err_mae, m_fLast_err_rmse, m_fLast_err_max );

		if (m_bPredictStress && pfs->m_bRefStressTensorSet)
			pfs->CalcStressDeviation( m_fLast_err_rmse_s, m_fLast_err_delta_p );

		// Compute real force error (per-component RMS, the unit of high_err_thresh and of the scaled local uncertainty)
		pfs->CalcAtomForceDeviation( pfs->m_faRealForceError );

		const std::vector<double> *psor = pfs->m_faSOR.empty() ? NULL : &pfs->m_faSOR;
		const std::vector<double> *pdtc = pfs->m_faDTC.empty() ? NULL : &pfs->m_faDTC;


		// All information present now: this frame enters the history of the selectors and the trigger
		for (z=0;z<KernelCount();z++)
			m_oaSelectors[ z ]->ProcessReferenceFrame( &pfs->m_faRealForceError, &pfs->m_faaLoc[ z ], psor, pdtc );

		m_pTrigger->ProcessReferenceFrame( &pfs->m_faRealForceError, &pfs->m_faaLoc, psor, pdtc );

		// A restart feeds these frames to the selectors and the trigger again
		m_oaHistoryFrames.Push( CPKXFlareHistoryFrame( pfs->m_faaLoc, pfs->m_faRealForceError ) );


		// Pick atom environments based on the Selector classes; they know all reference frames (including the current one) here,
		// but scaled_local fits c_a on the past ones only
		std::vector<std::vector<int> > iaa_env_ids( KernelCount() );

		for (z=0;z<KernelCount();z++)
			m_oaSelectors[ z ]->SelectEnvironmentsToAdd( iaa_env_ids[ z ], &pfs->m_faRealForceError,
				&pfs->m_faaLoc[ z ], psor, pdtc );

		// The scaled_local frame cap uses the scale factors the selectors used for this frame (empty = 1)
		if ((m_iFrameCap > 0) && (m_iFrameCapMethod == XFLARE_FRAME_CAP_SCALED_LOCAL)) {
			m_pImpl->m_pSGPModel->m_frame_cap_scale.resize( KernelCount() );
			for (z=0;z<KernelCount();z++)
				m_oaSelectors[ z ]->ScaleFactorsPerAtom( m_pImpl->m_pSGPModel->m_frame_cap_scale[ z ] );
		}

		for (z=0;z<KernelCount();z++)
			for (int z2=0;z2<(int)iaa_env_ids[ z ].size();z2++)
				iaa_added[ z ][ GetSystem()->m_iaType[ iaa_env_ids[ z ][ z2 ] ] ]++;

		ret = AddTrainingStructure( pfs, &iaa_env_ids );

		if (ret != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Could not add training structure (%s).\n\n",
				PK_GetErrorIDString( ret ) );
			return ret;
		}
	}



	ret = UpdateModel();

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Could not update model (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	m_iRefSteps++;
	m_iRunStepsRef++;

	if (std::find( m_iaOptimizeHyps.begin(), m_iaOptimizeHyps.end(), m_iRefSteps ) != m_iaOptimizeHyps.end()) {

		m_IN.pkiprintf( "\nOptimizing hyperparameters after reference step %d...\n", m_iRefSteps );

		ret = Optimize_Hyperparameters_LBFGS(
				25,     // max_steps
				2.0e-3, // thresh, per label
				1.0     // trust_radius, log space
			);

		if (ret != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Could not optimize hyperparameters (%s).\n\n",
				PK_GetErrorIDString( ret ) );
			return ret;
		}
	}

	// Last, so that it holds this step's counters and any new hyperparameters
	ret = WriteStateFile();

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Could not write state file (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	if (m_IN.HostIsCP2k()) {

		m_IN.pkiprintf( "Reference structures: %d\n", GetNumRefStructs() );
		m_IN.pkiprintf( "Reference atom environments (+ added in this step):\n" );

		for (z=0;z<KernelCount();z++) {

			std::vector<int> iaenvs;

			GetNumEnvironmentsBySpecies( iaenvs, z );

			std::string line = pk_string_format( " kernel %d:", z+1 );

			const size_t indent = line.length();

			for (int z2=0;z2<m_IN.GetSystem()->m_iNSpecies;z2++) {

				const std::string entry = pk_string_format( " %s %d (+%d)%s", m_IN.GetSystem()->m_saTypes[ z2 ].c_str(),
					iaenvs[ z2 ], iaa_added[ z ][ z2 ], (z2+1 < m_IN.GetSystem()->m_iNSpecies)?",":"" );

				// At most 70 characters per line: many species continue on the next one
				if (line.length() + entry.length() > 70) {
					m_IN.pkiprintf( "%s\n", line.c_str() );
					line.assign( indent, ' ' );
				}

				line += entry;
			}

			m_IN.pkiprintf( "%s\n", line.c_str() );
		}

		// -1 in the first frame, which has no prediction
		if (m_fLast_err_mae == -1.0)
			m_IN.pkiprintf( "No errors yet: this structure had no prediction\n" );
		else {

			m_IN.pkiprintf( "Force error [kJ/mol/angstrom]: MAE %.2f, RMSE %.2f, MAX %.2f\n",
				m_fLast_err_mae, m_fLast_err_rmse, m_fLast_err_max );

			// Energy and pressure errors have a sign: predicted - reference
			if (m_bPredictEnergy && pfs->m_bRefEnergySet)
				m_IN.pkiprintf( "Energy error [kJ/mol/atom]: %.4f\n",
					(pfs->m_fPredictedEnergy - pfs->m_fReferenceEnergy) / AtomCount() );

			if (m_fLast_err_rmse_s != -1.0)
				m_IN.pkiprintf( "Stress error [kJ/mol/angstrom^3]: RMSE %.4f, pressure error %.4f\n",
					m_fLast_err_rmse_s, m_fLast_err_delta_p );
		}
	}


	m_fLast_t_train = PKGetTime() - t0;

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddTrainingStructure( CPKSnapshot_XFlare *pfs, const std::vector<std::vector<int> > *env_ids ) {

	int ret, z;

	PK_TIMER_START_1( XFLARE_ML_AddTrainingStructure );

	CXF_Structure *str = (CXF_Structure*)pfs->m_pStructure;

	str->m_forces.Resize( 3*GetSystem()->GetAtomCount() );

	for (z=0;z<3*GetSystem()->GetAtomCount();z++)
		str->m_forces( z ) = pfs->m_vaReferenceForces[ z/3 ][ z%3 ] * m_fUnitFactor;

	// The model learns reference minus ZBL, Predict() adds ZBL back
	if (m_bZBLRepulsion)
		for (z=0;z<3*GetSystem()->GetAtomCount();z++)
			str->m_forces( z ) -= pfs->m_vaZBLForces[ z/3 ][ z%3 ] * m_fUnitFactor;

	if (m_bPredictEnergy && pfs->m_bRefEnergySet) {
		str->m_energy.Resize( 1 );
		if (m_bReferenceEnergyOffsetSet)
			str->m_energy( 0 ) = (pfs->m_fReferenceEnergy - m_fReferenceEnergyOffset) * m_fUnitFactor;
		else
			str->m_energy( 0 ) = pfs->m_fReferenceEnergy * m_fUnitFactor;
		if (m_bZBLRepulsion)
			str->m_energy( 0 ) -= pfs->m_fZBLEnergy * m_fUnitFactor;
	} else
		str->m_energy.Clear();

	// The ZBL stress is W / V
	if (m_bPredictStress && pfs->m_bRefStressTensorSet) {
		if (m_bZBLRepulsion)
			StressTensorToLabels( pfs->m_mReferenceStressTensor - pfs->m_mZBLVirial / str->m_volume, m_fUnitFactor, str->m_stresses );
		else
			StressTensorToLabels( pfs->m_mReferenceStressTensor, m_fUnitFactor, str->m_stresses );
	} else
		str->m_stresses.Clear();

	m_oaTrainingStructures.push_back( pfs );
	pfs->m_bSnapshotKeptForTraining = true;

	if (m_bWriteArchive) {

		// Store every reference frame as added, before any later CUR can drop it from the active model/restart
		ret = WriteStructureToArchive( pfs );

		if (ret != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddTrainingStructure(): Error: Could not write structure to archive (%s).\n\n",
				PK_GetErrorIDString( ret ) );
			PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
			return ret;
		}
	}


	m_pImpl->m_pSGPModel->add_training_structure( *str );

	// add_training_structure() was the kept kernel's last user
	m_pImpl->m_pSGPModel->free_kernel_mat( *str );


	ret = AddEnvironments( str, env_ids );

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddTrainingStructure(): Error: Could not add atom environments (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
		return ret;
	}


	pfs->m_iaEnvsAdded.assign( m_pImpl->m_pSGPModel->m_iaEnvsAdded.begin(), m_pImpl->m_pSGPModel->m_iaEnvsAdded.end() );


	if (m_bWriteClusters) {

		// Mark all atoms which are part of some cluster

		if (str->m_iaaaClusters.size() > 0) {
			for (z=0; z<(int)str->m_iaaaClusters[ 0 ].size(); z++) {
				if (pfs->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ 0 ] ] < 2)
					continue;
				for (int z2=0;z2<(int)str->m_iaaaClusters[ 0 ][ z ].size();z2++) // cluster atoms
					if (pfs->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ z2 ] ] == 0)
						pfs->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ z2 ] ] = 1;
			}
		}

		// Export clusters to Pseudo-XYZ file
		if ((str->m_iaaaClusters.size() > 0) && (m_pImpl->m_pSGPModel->m_new_restart == false)) {
			ret = ExportClusters( pfs, m_sClustersFileName.c_str() );
			if (ret != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddTrainingStructure(): Error: Could not export clusters (%s).\n\n",
					PK_GetErrorIDString( ret ) );
				PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
				return ret;
			}
		}
	}


	ret = UpdateRestartFile( pfs );

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddTrainingStructure(): Error: Could not update restart file (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
		return ret;
	}

	PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddEnvironments( /*Structure*/ void *str, const std::vector<std::vector<int> > *env_ids ) {

	PK_TIMER_START_1( XFLARE_ML_AddEnvironments );

	if (env_ids == NULL) {

		m_pImpl->m_pSGPModel->add_all_environments( *(CXF_Structure*)str, m_bCUR );

	} else {

		if ((int)env_ids->size() != m_pImpl->m_pSGPModel->m_n_kernels) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddEnvironments(): Error: Expected one list of atoms per kernel, but got " PK_PF_ST " lists for %d kernels.\n\n",
				env_ids->size(), m_pImpl->m_pSGPModel->m_n_kernels );
			PK_TIMER_STOP_1( XFLARE_ML_AddEnvironments );
			return PK_ERR_INTERNAL;
		}

		m_pImpl->m_pSGPModel->add_specific_environments( *(CXF_Structure*)str, *env_ids, m_bCUR );
	}

	PK_TIMER_STOP_1( XFLARE_ML_AddEnvironments );

	return PK_SUCCESS;
}




int CPKModel_XFlare::UpdateRestartFile( CPKSnapshot_XFlare *pfs ) {

	int ret;

	if (m_pImpl->m_pSGPModel->m_new_restart == true) {

		// Mirror any frames removed by run_CUR/remove_reference_strucs:
		// erase the same training structures here (descending, pre-removal indices)
		// so m_oaTrainingStructures stays parallel to the SparseGP arrays before the
		// recompute loop below and WriteNewRestart
		for (int r = (int)m_pImpl->m_pSGPModel->m_removed_frames.size() - 1; r >= 0; r--) {
			const int idx = m_pImpl->m_pSGPModel->m_removed_frames[ r ];
			// CUR never drops the just-added (current) frame; if it ever does, the instance frees it
			if (m_oaTrainingStructures[ idx ] == m_IN.GetCurrentSnapshot())
				m_oaTrainingStructures[ idx ]->m_bSnapshotKeptForTraining = false;
			else
				delete m_oaTrainingStructures[ idx ];
			m_oaTrainingStructures.erase( m_oaTrainingStructures.begin() + idx );
		}

		m_pImpl->m_pSGPModel->m_removed_frames.clear();

		// recompute m_iaEnvsAdded for all training structures
		for (int ikernel = 0; ikernel < (int)m_pImpl->m_pSGPModel->m_sparse_indices.size(); ikernel++) {

			// last structure already taken care of while cleaning after CUR
			for (int istr =0; istr < (int)m_pImpl->m_pSGPModel->m_sparse_indices[ ikernel ].size()-1; istr++) {

				// clear the bit
				for (int ienv=0; ienv < GetSystem()->GetAtomCount() ; ienv++)
					m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ] = bit_set_to( m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ], ikernel+1, 0 );

				if (m_pImpl->m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].size() == 0)
					continue;

				for (int ienv=0; ienv < GetSystem()->GetAtomCount(); ienv++) {

					for (int index=0; index < (int)m_pImpl->m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].size(); index++ ) {
						if (ienv == m_pImpl->m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].at( index )) {
							m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ] = bit_set_to( m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ], ikernel+1, 1 );
							break;
						}
					}
				}
			}
		}


		if (m_bWriteClusters) {

			// recompute first bit in m_iaEnvsAdded, from each frame's own clusters
			for (int istr=0; istr < (int)m_pImpl->m_pSGPModel->m_sparse_indices[ 0 ].size()-1; istr++) {

				CPKSnapshot_XFlare *snap = m_oaTrainingStructures[ istr ];
				const CXF_Structure *str = (CXF_Structure*)snap->m_pStructure;

				for (int ienv=0; ienv < GetSystem()->GetAtomCount(); ienv++)
					snap->m_iaEnvsAdded[ ienv ] = bit_set_to( snap->m_iaEnvsAdded[ ienv ], 0, 0 );

				if (str->m_iaaaClusters.size() == 0)
					continue;

				for (int ienv=0; ienv<(int)str->m_iaaaClusters[ 0 ].size(); ienv++) {
					if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ ienv ][ 0 ] ] < 2)
						continue;
					for (int z2=0;z2<(int)str->m_iaaaClusters[ 0 ][ ienv ].size();z2++)
						if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ ienv ][ z2 ] ] == 0)
							snap->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ ienv ][ z2 ] ] = 1;
				}
			}

			// Rewrite the clusters file into a temporary file, which then replaces it in one step
			if (((CXF_Structure*)pfs->m_pStructure)->m_iaaaClusters.size() > 0) {

				const std::string tmp = m_sClustersFileName + ".tmp";

				// Try to remove leftover tmp file from an earlier run
				remove( tmp.c_str() );

				// A file from an earlier run is backed up once
				if (!m_bClustersStarted) {
					FreeFileName( m_sClustersFileName.c_str() );
					m_bClustersStarted = true;
				}

				for (int istr=0; istr < (int)m_oaTrainingStructures.size(); istr++)
					if ((ret = ExportClusters( m_oaTrainingStructures[ istr ], tmp.c_str(), istr == 0 )) != PK_SUCCESS)
						return ret;

				if ((ret = RenameFileReplace( tmp.c_str(), m_sClustersFileName.c_str() )) != PK_SUCCESS)
					return ret;
			}
		}

		ret = WriteNewRestart();

	} else
		ret = WriteStructureToRestart( pfs, m_pImpl->m_pSGPModel->m_ref_frame_ids.back(), m_sRestartFileName.c_str() );

	return ret;
}




int CPKModel_XFlare::WriteNewRestart() {

	int ret;

	// Written into a temporary file, which then replaces the restart file in one step
	const std::string tmp = m_sRestartFileName + ".tmp";


	// Try to remove leftover tmp file from an earlier run
	remove( tmp.c_str() );

	// A file from an earlier run is backed up once
	if (!m_bRestartStarted) {
		FreeFileName( m_sRestartFileName.c_str() );
		m_bRestartStarted = true;
	}

	for (std::size_t istr = 0; istr < m_oaTrainingStructures.size(); istr++)
		if ((ret = WriteStructureToRestart( m_oaTrainingStructures[ istr ], m_pImpl->m_pSGPModel->m_ref_frame_ids[ istr ],
				tmp.c_str(), istr == 0 )) != PK_SUCCESS)
			return ret;

	if ((ret = RenameFileReplace( tmp.c_str(), m_sRestartFileName.c_str() )) != PK_SUCCESS)
		return ret;

	m_pImpl->m_pSGPModel->m_new_restart = false;

	return PK_SUCCESS;
}




int CPKModel_XFlare::ExportClusters( const CPKSnapshot_XFlare *snap, const char *s, const bool new_file ) {

	PK_TIMER_START_1( XFLARE_ML_ExportClusters );

	FILE *a;
	const CXF_Structure *str;
	int z, z0, ti, ti2;


	// Export clusters to Pseudo-XYZ file

	str = (CXF_Structure*)snap->m_pStructure;

	if (str == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ExportClusters(): Error: Structure == NULL.\n\n" );
		PK_TIMER_STOP_1( XFLARE_ML_ExportClusters );
		return PK_ERR_INVALID_CALL;
	}

	// On the first write of a _fresh_ run, back up any existing file and start a clean one.
	// A restart pre-sets the flag, so a continued run keeps appending to the existing file.
	// A new_file (the temporary file of a rewrite) is started without a backup
	if (new_file || !m_bClustersStarted) {

		// Renames an existing file to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.
		if (!new_file) {
			FreeFileName( s );
			m_bClustersStarted = true;
		}

		a = fopen( s, "wb" );

	} else
		a = fopen( s, "a+b" );

	if (a == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ExportClusters(): Error: Unable to write to clusters file \"%s\".\n\n",
			s );
		PK_TIMER_STOP_1( XFLARE_ML_ExportClusters );
		return PK_ERR_ACCESS_DENIED;
	}


	for (z0=0;z0<(int)str->m_iaaaClusters.size();z0++) {

		ti = 0;
		for (z=0;z<(int)str->m_iaaaClusters[ z0 ].size();z++)
			if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] > 1)
				ti++;

		ti2 = 0;
		for (z=0;z<(int)str->m_iaaaClusters[ z0 ].size();z++) {

			if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] < 2)
				continue;

			fprintf( a, "%d\n", (int)str->m_iaaaClusters[ z0 ][ z ].size() );

			fprintf( a, "# Frame %d, Kernel %d / " PK_PF_ST ", Cluster %d / %d, Central atom %s, ID %d, Forces in kJ/mol/A\n",
				snap->m_iID+1,
				z0+1, str->m_iaaaClusters.size(),
				ti2+1, ti,
				GetSystem()->m_saLabels[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ].c_str(),
				str->m_iaaaClusters[ z0 ][ z ][ 0 ]+1
			);

			for (int z2=0;z2<(int)str->m_iaaaClusters[ z0 ][ z ].size();z2++) {
				const CPKVector3 tv = snap->WrapVector(
					snap->m_vaPositions[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ] -
					snap->m_vaPositions[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] );
				fprintf( a, "%2s  %13.9f  %13.9f  %13.9f  %12.9f  %12.9f  %12.9f\n",
					GetSystem()->m_saLabels[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ].c_str(),
					tv[ 0 ], tv[ 1 ], tv[ 2 ],
					snap->m_vaReferenceForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 0 ],
					snap->m_vaReferenceForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 1 ],
					snap->m_vaReferenceForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 2 ]
				);
			}

			ti2++;
		}
	}

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_ExportClusters );

	return PK_SUCCESS;
}




int CPKModel_XFlare::UpdateModel() {

	PK_TIMER_START_1( XFLARE_ML_UpdateModel );

	if (m_iSolverMethod == XFLARE_SOLVER_QR)
		m_pImpl->m_pSGPModel->update_matrices_QR( false /* silent */ );
	else if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY_M)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky_M( true /* silent */ );
	else if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY_C)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky_C( true /* silent */ );
	else {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::UpdateModel(): Error: Unknown solver method %d.\n\n",
			m_iSolverMethod );
		PKABORT;
	}

	PK_TIMER_STOP_1( XFLARE_ML_UpdateModel );

	return PK_SUCCESS;
}




int CPKModel_XFlare::StartRestart() {

	FILE *a;

	if (!m_bRestartStarted) {
		a = OpenFileWrite( m_sRestartFileName.c_str() );
		m_bRestartStarted = true;
		fclose( a );
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::StartClustersFile() {

	if (!m_bWriteClusters)
		return PK_SUCCESS;

	FILE *a;

	if (!m_bClustersStarted) {
		a = OpenFileWrite( m_sClustersFileName.c_str() );
		m_bClustersStarted = true;
		fclose( a );
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::StartArchive() {

	if (!m_bWriteArchive)
		return PK_SUCCESS;

	FILE *a;

	if (!m_bArchiveStarted) {
		a = OpenFileWrite( m_sArchiveFileName.c_str() );
		m_bArchiveStarted = true;
		WriteIsolatedAtomsToArchive( a );
		fclose( a );
	}

	return PK_SUCCESS;
}




/**
 * @brief Write the isolated-atom energies to the start of the `structures.xyz` archive.
 *
 * One frame per species with `config_type=IsolatedAtom`, from which MACE takes its E0s.
 * Energies are written in `archive_unit`.
 */
void CPKModel_XFlare::WriteIsolatedAtomsToArchive( FILE *a ) const {

	int z, z2;

	if (m_SYS.m_faIsolatedAtomEnergy.empty())
		return;

	for (z=0;z<m_SYS.m_iNSpecies;z++) {

		int n = 0;
		double sum = 0.0, emin = 0.0, emax = 0.0;

		for (z2=0;z2<m_SYS.GetAtomCount();z2++) {

			if (m_SYS.m_iaType[ z2 ] != z)
				continue;

			const double e = m_SYS.m_faIsolatedAtomEnergy[ z2 ];

			if ((n == 0) || (e < emin))
				emin = e;
			if ((n == 0) || (e > emax))
				emax = e;

			sum += e;
			n++;
		}

		double ener = emin;

		// One energy per species in the archive. The average keeps the sum over all atoms of a frame
		if (emax - emin > 1.0e-6) {
			ener = sum / n;
			m_IN.pkiprintf_warn( "\nCPKModel_XFlare::WriteIsolatedAtomsToArchive(): Warning: The isolated-atom energies of %s range from %f to %f kJ mol^-1, writing the average %f to \"%s\".\n\n",
				m_SYS.m_saTypes[ z ].c_str(), emin, emax, ener, m_sArchiveFileName.c_str() );
		}

		fprintf( a, "1\n" );
		fprintf( a, "pbc=\"F F F\" Properties=species:S:1:pos:R:3:forces:R:3 config_type=IsolatedAtom energy=%.12f\n",
				 ener * m_fArchiveEnergyFactor );
		fprintf( a, "%2s  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f\n",
				 m_SYS.m_saTypes[ z ].c_str(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 );
	}
}




/**
 * @brief Append one reference frame to the `structures.xyz` archive.
 *
 * Unlike `prokyon.restart` (which is kept consistent with the active model and
 * loses frames pruned by CUR), this archive keeps every training structure ever
 * added, for future use. It is plain XYZ with no `m_iaEnvsAdded` bitmask column.
 * Energy, forces and stress are written in `archive_unit`.
 * Called at add-time, before any later pruning can drop the frame.
 */
int CPKModel_XFlare::WriteStructureToArchive( const CPKSnapshot_XFlare *snap ) {

	PK_TIMER_START_1( XFLARE_ML_WriteRestartData );

	FILE *a;
	int z;

	// On the first write of a _fresh_ run, back up any existing structures.xyz and
	// start a clean one. So this does not append to a file from a previous run.
	// A restart pre-sets the flag, so a continued run keeps appending to the existing file
	if (!m_bArchiveStarted) {

		// Renames an existing file to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.
		FreeFileName( m_sArchiveFileName.c_str() );

		a = fopen( m_sArchiveFileName.c_str(), "wb" );

		m_bArchiveStarted = true;

		if (a != NULL)
			WriteIsolatedAtomsToArchive( a );

	} else
		a = fopen( m_sArchiveFileName.c_str(), "a+b" );

	if (a == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::WriteStructureToArchive(): Error: Unable to write to structures archive file \"%s\".\n\n",
			m_sArchiveFileName.c_str() );
		PK_TIMER_STOP_1( XFLARE_ML_WriteRestartData );
		return PK_ERR_ACCESS_DENIED;
	}

	fprintf( a, "%d\n", GetSystem()->GetAtomCount() );
	fprintf( a, "Lattice=\"%.12f %.12f %.12f %.12f %.12f %.12f %.12f %.12f %.12f\"",
			 snap->m_mCell[ 0 ], snap->m_mCell[ 1 ], snap->m_mCell[ 2 ],
			 snap->m_mCell[ 3 ], snap->m_mCell[ 4 ], snap->m_mCell[ 5 ],
			 snap->m_mCell[ 6 ], snap->m_mCell[ 7 ], snap->m_mCell[ 8 ]
	);
	if (GetSystem()->IsPeriodic())
		fprintf( a, " pbc=\"T T T\"" );
	else
		fprintf( a, " pbc=\"F F F\"" );
	fprintf( a, " Properties=species:S:1:pos:R:3:forces:R:3" );
	if (snap->m_iID != -1)
		fprintf( a, " frame_index=%d", snap->m_iID+1 );
	if (snap->m_bRefEnergySet)
		fprintf( a, " energy=%.12f", snap->m_fReferenceEnergy * m_fArchiveEnergyFactor );
	// Row-major, in the ASE sign (positive under tension): the negative of the host's tensor
	if (snap->m_bRefStressTensorSet) {
		const CPKMatrix3 & st = snap->m_mReferenceStressTensor;
		const double f = -m_fArchiveEnergyFactor;
		fprintf( a, " stress=\"%.12f %.12f %.12f %.12f %.12f %.12f %.12f %.12f %.12f\"",
				 st( 0, 0 ) * f, st( 0, 1 ) * f, st( 0, 2 ) * f,
				 st( 1, 0 ) * f, st( 1, 1 ) * f, st( 1, 2 ) * f,
				 st( 2, 0 ) * f, st( 2, 1 ) * f, st( 2, 2 ) * f
		);
	}
	fprintf( a, "\n" );

	for (z=0;z<GetSystem()->GetAtomCount();z++)
		fprintf( a, "%2s  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f\n",
				 GetSystem()->m_saLabels[ z ].c_str(),
				 snap->m_vaPositions[ z ][ 0 ], snap->m_vaPositions[ z ][ 1 ], snap->m_vaPositions[ z ][ 2 ],
				 snap->m_vaReferenceForces[ z ][ 0 ] * m_fArchiveEnergyFactor,
				 snap->m_vaReferenceForces[ z ][ 1 ] * m_fArchiveEnergyFactor,
				 snap->m_vaReferenceForces[ z ][ 2 ] * m_fArchiveEnergyFactor
		);

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_WriteRestartData );

	return PK_SUCCESS;
}




int CPKModel_XFlare::WriteStructureToRestart( const CPKSnapshot_XFlare *snap, int ref_id, const char *s, const bool new_file ) {

	PK_TIMER_START_1( XFLARE_ML_WriteRestartData );

	FILE *a;
	int z;

	// On the first write of a _fresh_ run, back up any existing prokyon.restart and
	// start a clean one. So this does not append to a file from a previous run.
	// A restart pre-sets the flag, so a continued run keeps appending to the existing file.
	// A new_file (the temporary file of a rewrite) is started without a backup
	if (new_file || !m_bRestartStarted) {

		// Renames an existing file to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.
		if (!new_file) {
			FreeFileName( s );
			m_bRestartStarted = true;
		}

		a = fopen( s, "wb" );

	} else
		a = fopen( s, "a+b" );

	if (a == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::WriteStructureToRestart(): Error: Unable to write to restart file \"%s\".\n\n",
			s );
		PK_TIMER_STOP_1( XFLARE_ML_WriteRestartData );
		return PK_ERR_ACCESS_DENIED;
	}



	fprintf( a, "%d\n", GetSystem()->GetAtomCount() );
	fprintf( a, "Lattice=\"%.12f %.12f %.12f %.12f %.12f %.12f %.12f %.12f %.12f\"",
			 snap->m_mCell[ 0 ], snap->m_mCell[ 1 ], snap->m_mCell[ 2 ],
			 snap->m_mCell[ 3 ], snap->m_mCell[ 4 ], snap->m_mCell[ 5 ],
			 snap->m_mCell[ 6 ], snap->m_mCell[ 7 ], snap->m_mCell[ 8 ]
	);
	if (GetSystem()->IsPeriodic())
		fprintf( a, " pbc=\"T T T\"" );
	else
		fprintf( a, " pbc=\"F F F\"" );
	fprintf( a, " Properties=species:S:1:pos:R:3:forces:R:3:pk_type:I:1" );
	if (snap->m_iID != -1)
		fprintf( a, " frame_index=%d", snap->m_iID+1 );
	fprintf( a, " ref_index=%d", ref_id );
	if (snap->m_bRefEnergySet)
		fprintf( a, " energy=%.12f", snap->m_fReferenceEnergy );
	// In kJ mol^-1 Angstrom^-3, row-major
	if (snap->m_bRefStressTensorSet) {
		const CPKMatrix3 & st = snap->m_mReferenceStressTensor;
		fprintf( a, " stress=\"%.12f %.12f %.12f %.12f %.12f %.12f %.12f %.12f %.12f\"",
				 st( 0, 0 ), st( 0, 1 ), st( 0, 2 ),
				 st( 1, 0 ), st( 1, 1 ), st( 1, 2 ),
				 st( 2, 0 ), st( 2, 1 ), st( 2, 2 )
		);
	}
	fprintf( a, "\n" );

	for (z=0;z<GetSystem()->GetAtomCount();z++)
		fprintf( a, "%2s  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %d\n",
				 GetSystem()->m_saLabels[ z ].c_str(),
				 snap->m_vaPositions[ z ][ 0 ], snap->m_vaPositions[ z ][ 1 ], snap->m_vaPositions[ z ][ 2 ],
				 snap->m_vaReferenceForces[ z ][ 0 ], snap->m_vaReferenceForces[ z ][ 1 ], snap->m_vaReferenceForces[ z ][ 2 ],
				 snap->m_iaEnvsAdded[ z ]
		);

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_WriteRestartData );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B1( double cutoff, int n_rad, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( 0 ); // l_max, this zero is *required*

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B1 *pdesc = new CXF_B1(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	);

	if (agnesi)
		pdesc->init_agnesi();

	pdesc->m_bFastBranch = m_bBranchLoadFast;

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B1( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	// The neighbor list has to reach the largest pair cutoff, and radial_hyps[ 1 ]
	// is only the fallback endpoint of the radial basis (each pair overrides it
	// with its own cutoff), so the maximum is the honest value for both.
	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( *std::max_element( n_rad.begin(), n_rad.end() ) ); // Largest per-species size
	descriptor_settings.push_back( 0 ); // l_max, this zero is *required*

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B1 *pdesc = new CXF_B1(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs,
		n_rad
	);

	if (agnesi)
		pdesc->init_agnesi();

	pdesc->m_bFastBranch = m_bBranchLoadFast;

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2( double cutoff, int n_rad, int l_max, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B2 *pdesc = new CXF_B2(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	);

	if (agnesi)
		pdesc->init_agnesi();

	pdesc->m_bFastBranch = m_bBranchLoadFast;

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, int l_max, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( *std::max_element( n_rad.begin(), n_rad.end() ) ); // Largest per-species size
	descriptor_settings.push_back( l_max );

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B2 *pdesc = new CXF_B2(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs,
		n_rad
	);

	if (agnesi)
		pdesc->init_agnesi();

	pdesc->m_bFastBranch = m_bBranchLoadFast;

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Simple( double cutoff, int n_rad, int l_max, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B2_Simple *pdesc = new CXF_B2_Simple(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	);

	if (agnesi)
		pdesc->init_agnesi();

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Simple( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, int l_max, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( *std::max_element( n_rad.begin(), n_rad.end() ) ); // Largest per-species size
	descriptor_settings.push_back( l_max );

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B2_Simple *pdesc = new CXF_B2_Simple(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs,
		n_rad
	);

	if (agnesi)
		pdesc->init_agnesi();

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Norm( double cutoff, int n_rad, int l_max, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B2_Norm *pdesc = new CXF_B2_Norm(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	);

	if (agnesi)
		pdesc->init_agnesi();

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Norm( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, int l_max, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( *std::max_element( n_rad.begin(), n_rad.end() ) ); // Largest per-species size
	descriptor_settings.push_back( l_max );

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B2_Norm *pdesc = new CXF_B2_Norm(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs,
		n_rad
	);

	if (agnesi)
		pdesc->init_agnesi();

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B3( double cutoff, int n_rad, int l_max, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B3 *pdesc = new CXF_B3(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	);

	if (agnesi)
		pdesc->init_agnesi();

	pdesc->m_bFastBranch = m_bBranchLoadFast;

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B3( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, int l_max, const char *cutoff_function,
		std::vector<double> cutoff_hyps, const char *radial_basis ) {

	std::vector<double> radial_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( *std::max_element( n_rad.begin(), n_rad.end() ) ); // Largest per-species size
	descriptor_settings.push_back( l_max );

	// Agnesi is a transformed Chebyshev basis, switched on by init_agnesi()
	const bool agnesi = (strcmp_nocase( radial_basis, "agnesi" ) == 0);

	CXF_B3 *pdesc = new CXF_B3(
		m_IN,
		agnesi ? "chebyshev" : radial_basis, // Radial basis set
		cutoff_function, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs,
		n_rad
	);

	if (agnesi)
		pdesc->init_agnesi();

	pdesc->m_bFastBranch = m_bBranchLoadFast;

	m_pImpl->m_oaDescriptors.push_back( pdesc );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_TwoBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_pImpl->m_oaDescriptors.push_back( new CXF_TwoBody(
		m_IN,
		cutoff,
		GetSystem()->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_ThreeBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_pImpl->m_oaDescriptors.push_back( new CXF_ThreeBody(
		m_IN,
		cutoff,
		GetSystem()->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_ThreeBody_Wide( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_pImpl->m_oaDescriptors.push_back( new CXF_ThreeBodyWide(
		m_IN,
		cutoff,
		GetSystem()->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_FourBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_pImpl->m_oaDescriptors.push_back( new CXF_FourBody(
		m_IN,
		cutoff,
		GetSystem()->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Custom( double cutoff, int n_rad, int l_max, std::string custom_cut,
		std::vector<double> custom_cut_hyps, std::string custom_rad, std::vector<double> custom_rad_hyps ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	if (custom_cut.length() != 0)
		cutoff_hyps = custom_cut_hyps;
	else
		custom_cut = "quadratic";

	if (custom_rad.length() != 0) {
		if (custom_rad_hyps.size() != 0)
			radial_hyps = custom_rad_hyps;
		else {
			radial_hyps.push_back( 0 );
			radial_hyps.push_back( cutoff );
		}
	} else {
		custom_rad = "chebyshev";
		radial_hyps.push_back( 0 );
		radial_hyps.push_back( cutoff );
	}

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B2(
		m_IN,
		custom_rad, // Radial basis set
		custom_cut, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::BuildCutoffMatrix(
		int mode, const std::vector<double> & values, CPKLAMatrixD & cutoffs, std::string & err
	) const {

	char buf[ 256 ];

	const int n_types = GetSystem()->m_iNSpecies;
	const int n_given = (int)values.size();

	int n_needed; // how many values this mode expects
	const char *mode_name;

	switch( mode ) {
		case XFLARE_CUTOFF_MODE_UNIFORM:
			n_needed = 1;
			mode_name = "uniform";
			break;
		case XFLARE_CUTOFF_MODE_CENTRAL:
			n_needed = n_types;
			mode_name = "central";
			break;
		case XFLARE_CUTOFF_MODE_NEIGHBOR:
			n_needed = n_types;
			mode_name = "neighbor";
			break;
		case XFLARE_CUTOFF_MODE_PAIRS:
			n_needed = n_types * ( n_types + 1 ) / 2;
			mode_name = "pairs";
			break;
		default:
			snprintf( buf, sizeof(buf), "Unknown cutoff mode %d.", mode );
			err = buf;
			return PK_ERR_INVALID_PARAMETER;
	}

	if (n_given != n_needed) {
		snprintf( buf, sizeof(buf), "Cutoff mode \"%s\" needs %d value(s) for %d species, but %d were given.",
			mode_name, n_needed, n_types, n_given );
		err = buf;
		return PK_ERR_INVALID_PARAMETER;
	}

	for (int z = 0; z < n_given; z++) {
		if (!std::isfinite( values[ z ] ) || (values[ z ] <= 0)) {
			snprintf( buf, sizeof(buf), "Cutoff value %d is %f; every cutoff must be finite and positive.",
				z + 1, values[ z ] );
			err = buf;
			return PK_ERR_INVALID_PARAMETER;
		}
	}

	cutoffs = CPKLAMatrixD::Zero( m_IN, n_types, n_types );

	switch( mode ) {

		case XFLARE_CUTOFF_MODE_UNIFORM:
			cutoffs = CPKLAMatrixD::Constant( m_IN, n_types, n_types, values[ 0 ] );
			break;

		// Depends on the central species only, i.e. every column is identical.
		case XFLARE_CUTOFF_MODE_CENTRAL:
			for (int a = 0; a < n_types; a++)
				for (int b = 0; b < n_types; b++)
					cutoffs( a, b ) = values[ a ];
			break;

		// Depends on the neighbor species only, i.e. every row is identical.
		case XFLARE_CUTOFF_MODE_NEIGHBOR:
			for (int a = 0; a < n_types; a++)
				for (int b = 0; b < n_types; b++)
					cutoffs( a, b ) = values[ b ];
			break;

		// Row-major upper triangle including the diagonal:
		// ( 0,0 ), ( 0,1 ), ... ( 0,n-1 ), ( 1,1 ), ... ( n-1,n-1 ).
		case XFLARE_CUTOFF_MODE_PAIRS: {
			int counter = 0;
			for (int a = 0; a < n_types; a++) {
				for (int b = a; b < n_types; b++) {
					cutoffs( a, b ) = values[ counter ];
					cutoffs( b, a ) = values[ counter ];
					counter++;
				}
			}
			break;
		}
	}

	return PK_SUCCESS;
}




void CPKModel_XFlare::PrintCutoffMatrix( const CPKLAMatrixD & cutoffs ) const {

	const int n_types = GetSystem()->m_iNSpecies;

	m_IN.pkiprintf( "(rows: central atom type, columns: neighbor atom type):\n\n" );

	m_IN.pkiprintf( "    %-4s", "" );
	for (int b = 0; b < n_types; b++)
		m_IN.pkiprintf( "%8s", GetSystem()->m_saTypes[ b ].c_str() );
	m_IN.pkiprintf( "\n" );

	for (int a = 0; a < n_types; a++) {
		m_IN.pkiprintf( "    %-4s", GetSystem()->m_saTypes[ a ].c_str() );
		for (int b = 0; b < n_types; b++)
			m_IN.pkiprintf( "%8.3f", cutoffs( a, b ) );
		m_IN.pkiprintf( "\n" );
	}

	m_IN.pkiprintf( "\n" );
}




void CPKModel_XFlare::PrintNBasRad( const std::vector<int> & nbas_rad ) const {

	const int n_types = GetSystem()->m_iNSpecies;

	m_IN.pkiprintf( "(per neighbor atom type):\n\n" );

	m_IN.pkiprintf( "    %-4s", "" );
	for (int b = 0; b < n_types; b++)
		m_IN.pkiprintf( "%8s", GetSystem()->m_saTypes[ b ].c_str() );
	m_IN.pkiprintf( "\n" );

	m_IN.pkiprintf( "    %-4s", "" );
	for (int b = 0; b < n_types; b++)
		m_IN.pkiprintf( "%8d", nbas_rad[ b ] );
	m_IN.pkiprintf( "\n\n" );
}




void CPKModel_XFlare::PrintCURTypeCaps() const {

	m_IN.pkiprintf( PK_COL_WHITE, "\n>>>> CUR Sparsification >>>>\n\n" );

	// The caps follow from each kernel's nenvs_avg and nenvs_min and the composition
	std::vector<std::vector<int> > caps( KernelCount() );
	std::vector<int> cap_total( KernelCount(), 0 );
	char buf[ 32 ];
	int z, k;

	for (k=0;k<KernelCount();k++) {
		caps[ k ] = m_pImpl->m_pSGPModel->CUR_type_caps( k );
		for (z=0;z<(int)caps[ k ].size();z++)
			cap_total[ k ] += caps[ k ][ z ];
	}

	m_IN.pkiprintf( "  Maximum number of retained sparse atom environments per atom type:\n\n" );

	m_IN.pkiprintf( "    %-8s", "" );
	for (k=0;k<KernelCount();k++) {
		snprintf( buf, sizeof(buf), "Kernel %d", k+1 );
		m_IN.pkiprintf( "%13s", buf );
	}
	m_IN.pkiprintf( "\n" );

	for (z=0;z<GetSystem()->m_iNSpecies;z++) {
		m_IN.pkiprintf( "    %-8s", GetSystem()->m_saTypes[ z ].c_str() );
		for (k=0;k<KernelCount();k++)
			m_IN.pkiprintf( "%13d", caps[ k ][ z ] );
		m_IN.pkiprintf( "\n" );
	}

	m_IN.pkiprintf( "    --------" );
	for (k=0;k<KernelCount();k++)
		m_IN.pkiprintf( "-------------" );
	m_IN.pkiprintf( "\n" );

	m_IN.pkiprintf( "    %-8s", "Total" );
	for (k=0;k<KernelCount();k++)
		m_IN.pkiprintf( "%13d", cap_total[ k ] );
	m_IN.pkiprintf( "\n" );

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<< CUR Sparsification <<<<\n\n" );
}




int CPKModel_XFlare::GetNumEnvironments() const {

	return m_pImpl->m_pSGPModel->m_n_sparse;
}




void CPKModel_XFlare::GetNumEnvironmentsBySpecies( std::vector<int> & res, int kernel ) const {

	int z;

	res.resize( GetSystem()->m_iNSpecies );
	for (z=0;z<GetSystem()->m_iNSpecies;z++)
		res[ z ] = 0;

	// Created with the first training structure
	if (m_pImpl->m_pSGPModel->m_sparse_descriptors.empty())
		return;

	for (z=0;z<GetSystem()->m_iNSpecies;z++) {
		if (kernel == -1) {
			// Sum over all kernels, as QueryModelStatus_IntArray() with idx < 0
			for (int k=0;k<KernelCount();k++)
				res[ z ] += m_pImpl->m_pSGPModel->m_sparse_descriptors[ k ].m_n_clusters_by_type[ z ];
		} else {
			res[ z ] = m_pImpl->m_pSGPModel->m_sparse_descriptors[ kernel ].m_n_clusters_by_type[ z ];
		}
	}
}




int CPKModel_XFlare::GetNumRefStructs() const {

	return m_pImpl->m_pSGPModel->m_n_strucs;
}




CXF_Structure* CPKModel_XFlare::BuildPreviewStructure() const {

	const CPKSnapshot_XFlare *psnap = (CPKSnapshot_XFlare*)m_pPreviewSnapshot;

	if (psnap == NULL)
		return NULL;

	if (!psnap->m_bPositionsSet) {
		m_IN.pkiprintf_warn( "\n  Warning: The preview frame has no atom positions.\n\n" );
		return NULL;
	}

	if (m_SYS.IsPeriodic() && !psnap->m_bCellSet) {
		m_IN.pkiprintf_warn( "\n  Warning: The system is periodic, but the preview frame has no cell vectors.\n\n" );
		return NULL;
	}

	if (m_SYS.IsPeriodic())
		return new CXF_Structure(
			m_IN,
			psnap->m_mCell,
			m_SYS.m_iaType,
			psnap->m_vaPositions,
			m_fMaxCutoff,
			m_pImpl->m_oaDescriptors,
			false
		);
	else
		return new CXF_Structure(
			m_IN,
			m_SYS.m_iaType,
			psnap->m_vaPositions,
			m_fMaxCutoff,
			m_pImpl->m_oaDescriptors,
			false
		);
}




double CPKModel_XFlare::EstimateMaxMemory( const CXF_Structure *pstr, int n_strucs ) const {

	if (pstr == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::EstimateMaxMemory(): Error: pstr == NULL.\n\n" );
		return -1.0;
	}

	double mem = 0.0;

	const int n_atoms = m_SYS.GetAtomCount();
	const double n_labels = (n_atoms*3.0 + 7.0) * n_strucs;
	double envs_total = 0.0;
	double kuf_total = 0.0, kuf_max = 0.0;


	for (int z=0;z<KernelCount();z++) {

		// Gather all relevant statistics

		const CXF_DescriptorValues & pdv = pstr->m_descriptors[ z ];

		const int n_descvals = pdv.m_n_descriptors; // Number of descriptor values per kernel

		int nbtot = 0;
		for (int z2=0;z2<(int)pdv.m_n_neighbors_by_type.size();z2++)
			nbtot += pdv.m_n_neighbors_by_type[ z2 ];

		// At most all atoms of all frames. CUR only prunes to the caps once env_buffer new envs were added
		double n_max_envs = (double)n_strucs * n_atoms;
		if (m_bCUR) {
			std::vector<int> caps = m_pImpl->m_pSGPModel->CUR_type_caps( z );
			double n_cap_envs = m_iaCURBuffer[ z ];
			for (int z2=0;z2<(int)m_SYS.m_iNSpecies;z2++)
				n_cap_envs += caps[ z2 ];
			n_max_envs = std::min( n_max_envs, n_cap_envs );
		}
		envs_total += n_max_envs;


		// Cumulate memory per kernel

		// Kuu block for this kernel
		mem += (double)n_max_envs * n_max_envs * sizeof(double);
		//m_IN.pkiprintf( "@ Kuu block k=%d, size=%s\n", z+1, FormatBytes( (double)n_max_envs * n_max_envs * sizeof(double) ).c_str() );

		// Kuf block for this kernel
		mem += (double)n_max_envs * n_labels * sizeof(double);
		//m_IN.pkiprintf( "@ Kuf block k=%d, size=%s\n", z+1, FormatBytes( (double)n_max_envs * n_labels * sizeof(double) ).c_str() );
		kuf_total += n_max_envs * n_labels * sizeof(double);
		kuf_max = std::max( kuf_max, n_max_envs * n_labels * sizeof(double) );

		// DESCVALS_descriptors for this kernel (once per structure and species, same size for each structure)
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			mem += (double)n_strucs * n_descvals * n_atoms * PK_XFLARE_LOWPREC_DESC_VALS / 8;
			//m_IN.pkiprintf( "@ DESCVALS_descriptors k=%d, size=%s\n", z+1, FormatBytes( (double)n_strucs * n_descvals * n_atoms * PK_XFLARE_LOWPREC_DESC_VALS / 8 ).c_str() );
		#else
			mem += (double)n_strucs * n_descvals * n_atoms * sizeof(double);
		#endif

		// CLDESC_descriptors for this kernel (once per species, scales with the number of total envs per species)
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			mem += (double)n_max_envs * n_descvals * PK_XFLARE_LOWPREC_DESC_VALS / 8;
			//m_IN.pkiprintf( "@ CLDESC_descriptors k=%d, size=%s\n", z+1, FormatBytes( (double)n_max_envs * n_descvals * PK_XFLARE_LOWPREC_DESC_VALS / 8 ).c_str() );
		#else
			mem += (double)n_max_envs * n_descvals * sizeof(double);
		#endif

		// DESCVALS_neighbor_coordinates, descriptor_force_dots, cutoff_dervs: 3 values per neighbor each
		mem += (double)n_strucs * 9 * nbtot * sizeof(double);


		// Descriptor specific structures

		if (pdv.m_descriptor_force_dervs.size() != 0) { // B1

			double tf = 0.0;
			for (int z2=0;z2<(int)pdv.m_descriptor_force_dervs.size();z2++)
				#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
					tf += (double)n_strucs * 3.0 * pdv.m_n_neighbors_by_type[ z2 ] * pdv.m_descriptor_force_dervs[ z2 ].GetCols() * PK_XFLARE_LOWPREC_FORCE_DERVS / 8;
				#else
					tf += (double)n_strucs * 3.0 * pdv.m_n_neighbors_by_type[ z2 ] * pdv.m_descriptor_force_dervs[ z2 ].GetCols() * sizeof(double);
				#endif
			mem += tf;
			//m_IN.pkiprintf( "@ B1 sbfd k=%d, size=%s\n", z+1, FormatBytes( tf ).c_str() );

		}
		#ifdef PK_XFLARE_LOWMEM // Otherwise, B2 and B3 also store descriptor_force_dervs
		else if (pdv.m_single_bond_force_dervs.GetCols() != 0) { // B2

			const int n_sbfd_cols = pdv.m_single_bond_force_dervs.GetCols(); // Columns of single_bond_force_dervs per kernel

			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
				mem += (double)n_strucs * 3 * nbtot * n_sbfd_cols * PK_XFLARE_LOWPREC_FORCE_DERVS / 8;
				//m_IN.pkiprintf( "@ B2 sbfd k=%d, nbtot=%d, cols=%d, size=%s\n", z+1, nbtot, n_sbfd_cols, FormatBytes( (double)n_strucs * 3 * nbtot * n_sbfd_cols * PK_XFLARE_LOWPREC_FORCE_DERVS / 8 ).c_str() );
			#else
				mem += (double)n_strucs * 3 * nbtot * n_sbfd_cols * sizeof(double);
			#endif

			const int n_sbv_rows = pdv.m_single_bond_vals.GetRows();
			mem += (double)n_strucs * n_sbv_rows * n_atoms * sizeof(double);
			//m_IN.pkiprintf( "@ B2 sbv k=%d, size=%s\n", z+1, FormatBytes( (double)n_strucs * n_sbv_rows * n_atoms * sizeof(double) ).c_str() );

		} else if (pdv.m_complex_single_bond_force_dervs.GetCols() != 0) { // B3

			const int n_complex_sbfd_cols = pdv.m_complex_single_bond_force_dervs.GetCols(); // Columns of complex_single_bond_force_dervs per kernel

			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
				mem += (double)n_strucs * 3 * nbtot * n_complex_sbfd_cols * 2 * PK_XFLARE_LOWPREC_FORCE_DERVS / 8;
				//m_IN.pkiprintf( "@ B3 sbfd k=%d, nbtot=%d, cols=%d, size=%s\n", z+1, nbtot, n_complex_sbfd_cols, FormatBytes( (double)n_strucs * 3 * nbtot * n_complex_sbfd_cols * 2 * PK_XFLARE_LOWPREC_FORCE_DERVS / 8 ).c_str() );
			#else
				mem += (double)n_strucs * 3 * nbtot * n_complex_sbfd_cols * 2 * sizeof(double);
			#endif

			const int n_complex_sbv_rows = pdv.m_complex_single_bond_vals.GetRows();
			mem += (double)n_strucs * n_complex_sbv_rows * n_atoms * 2 * sizeof(double);
			//m_IN.pkiprintf( "@ B3 sbv k=%d, size=%s\n", z+1, FormatBytes( (double)n_strucs * n_complex_sbv_rows * n_atoms * 2 * sizeof(double) ).c_str() );
		}
		#endif
	}

	// STRUCTURE_relative_positions
	mem += (double)n_strucs * 4 * pstr->m_n_neighbors * sizeof(double);


	// Sum of env.s over all kernels and species
	const double kuu_size = (double)envs_total * envs_total * sizeof(double);


	// Cumulate memory "not per kernel"

	// Kuu matrix (stacked)
	mem += kuu_size;
	//m_IN.pkiprintf( "@ Kuu total, size=%s\n", FormatBytes( kuu_size ).c_str() );

	// R_inv + L_inv
	mem += 2.0 * kuu_size;

	// CMat_e, CMat_f, CMat_s (Cholesky_M: the KnK cache of the same size)
	if (m_iSolverMethod != XFLARE_SOLVER_QR)
		mem += 3.0 * kuu_size;


	// Temporary matrices: the larger of the solver's and those for adding and removing envs

	double mem_solver;
	if (m_iSolverMethod == XFLARE_SOLVER_QR) // Two Kuu-sized matrices, A and its factorization
		mem_solver = 2.0 * kuu_size + 2.0 * (n_labels + envs_total) * envs_total * sizeof(double);
	else
		mem_solver = 4.0 * kuu_size;

	// Adding and removing envs was measured to take about all Kuf blocks plus the largest one
	mem += std::max( mem_solver, kuf_total + kuf_max );


	// Allocator overhead, thread buffers and fast branch caches; from the peak memory of H2O and ChCl runs
	const double safety_factor = 1.25;

	return safety_factor * mem;
}




int CPKModel_XFlare::FrameCapFromMemory( const CXF_Structure *pstr, double max_memory ) const {

	int n_strucs;

	// Try how high we can go with nstrucs before hitting the limit.
	// This is a stupid brute-force approach (as currently the memory consumption is linear in n_strucs,
	// but it will still work if the memory will ever become non-linear in n_strucs).

	for (n_strucs=1;n_strucs<10000;n_strucs++) {
		const double mem = EstimateMaxMemory( pstr, n_strucs );
		if (mem <= 0.0) // Estimate failed somehow
			return -1;
		//m_IN.pkiprintf( "@ %d %s\n", n_strucs, FormatBytes( mem ).c_str() );
		if (mem > max_memory*1024.0*1024.0*1024.0)
			return n_strucs-1 - m_iFrameBuffer;
	}

	// Only reached when n_strucs == 10000
	return n_strucs - m_iFrameBuffer;
}




// Value of "key=..." in an extended XYZ comment line, without the quotes of a quoted value
static bool GetCommentValue( const std::string & comment, const char *key, std::string & value ) {

	const std::string k = std::string( key ) + "=";
	std::size_t p, q;

	// Only a whole key, not the end of a longer one
	p = 0;
	while ((p = comment.find( k, p )) != std::string::npos) {
		if ((p == 0) || (comment[ p-1 ] == ' ') || (comment[ p-1 ] == '\t'))
			break;
		p++;
	}

	if (p == std::string::npos)
		return false;

	p += k.length();

	if ((p < comment.length()) && (comment[ p ] == '"')) {
		p++;
		q = comment.find( '"', p );
		if (q == std::string::npos)
			return false;
	} else
		q = comment.find_first_of( " \t\r\n", p );

	value = comment.substr( p, (q == std::string::npos) ? std::string::npos : q-p );

	return true;
}




int CPKModel_XFlare::ReadRestartFrame( FILE *a, CPKSnapshot_XFlare *snap, int & ref_id ) {

	std::vector<std::string> labels;
	std::vector<std::vector<double> > cols;
	std::string comment, value;
	double tf[ 9 ];
	int z, ret;


	ref_id = -1;

	ret = m_IN.ReadXYZ( a, snap->m_vaPositions, &labels, &comment, &cols );

	if (ret != PK_SUCCESS)
		return ret;

	if ((int)snap->m_vaPositions.size() != GetSystem()->GetAtomCount()) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFrame(): Error: Frame has " PK_PF_ST " atoms, but the system has %d.\n\n",
			snap->m_vaPositions.size(), GetSystem()->GetAtomCount() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	snap->m_vaReferenceForces.resize( GetSystem()->GetAtomCount() );
	snap->m_iaEnvsAdded.resize( GetSystem()->GetAtomCount() );

	for (z=0;z<GetSystem()->GetAtomCount();z++) {

		if (labels[ z ] != GetSystem()->m_saLabels[ z ]) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFrame(): Error: Atom %d is \"%s\", but \"%s\" in the system.\n\n",
				z+1, labels[ z ].c_str(), GetSystem()->m_saLabels[ z ].c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		// Three force columns and the pk_type bitmask
		if (cols[ z ].size() != 4) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFrame(): Error: Expected 8 columns, but atom %d has " PK_PF_ST ".\n\n",
				z+1, cols[ z ].size()+4 );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		snap->m_vaReferenceForces[ z ] = CPKVector3( cols[ z ][ 0 ], cols[ z ][ 1 ], cols[ z ][ 2 ] );

		// Bit 0: atom in a cluster, bit k: sparse environment of kernel k
		if ((cols[ z ][ 3 ] < 0) || (cols[ z ][ 3 ] != floor( cols[ z ][ 3 ] )) ||
				(cols[ z ][ 3 ] >= (double)(1u << (KernelCount()+1)))) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFrame(): Error: pk_type %g of atom %d does not fit %d kernel(s).\n\n",
				cols[ z ][ 3 ], z+1, KernelCount() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		snap->m_iaEnvsAdded[ z ] = (unsigned int)cols[ z ][ 3 ];
	}

	snap->m_bPositionsSet = true;
	snap->m_bRefForcesSet = true;

	if (GetSystem()->IsPeriodic()) {
		if (!GetCommentValue( comment, "Lattice", value ) ||
				(sscanf( value.c_str(), "%lf %lf %lf %lf %lf %lf %lf %lf %lf",
					&tf[ 0 ], &tf[ 1 ], &tf[ 2 ], &tf[ 3 ], &tf[ 4 ], &tf[ 5 ], &tf[ 6 ], &tf[ 7 ], &tf[ 8 ] ) != 9)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFrame(): Error: No valid \"Lattice\" in the comment line of a periodic system.\n\n" );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		if (snap->SetCellVectors( CPKVector3( tf[ 0 ], tf[ 1 ], tf[ 2 ] ), CPKVector3( tf[ 3 ], tf[ 4 ], tf[ 5 ] ),
				CPKVector3( tf[ 6 ], tf[ 7 ], tf[ 8 ] ) ) != PK_SUCCESS)
			return PK_ERR_INVALID_FILE_FORMAT;
		snap->m_bCellSet = true;
	}

	if (GetCommentValue( comment, "energy", value )) {
		if (IsValidFloat( value.c_str() )) {
			snap->m_fReferenceEnergy = atof( value.c_str() ); // kJ/mol, as written
			snap->m_bRefEnergySet = true;
		} else
			m_IN.pkiprintf_warn( "\nWarning: Energy \"%s\" is not a valid float.\n\n", value.c_str() );
	// ReadRestartFile() counts the frames without energy in one warning
	//} else if (m_bPredictEnergy)
	//	m_IN.pkiprintf_warn( "\nWarning: Energy not found in comment line.\n\n" );
	}

	if (GetCommentValue( comment, "stress", value )) {
		if (sscanf( value.c_str(), "%lf %lf %lf %lf %lf %lf %lf %lf %lf",
				&tf[ 0 ], &tf[ 1 ], &tf[ 2 ], &tf[ 3 ], &tf[ 4 ], &tf[ 5 ], &tf[ 6 ], &tf[ 7 ], &tf[ 8 ] ) == 9) {
			for (z=0;z<9;z++)
				snap->m_mReferenceStressTensor( z/3, z%3 ) = tf[ z ]; // kJ/mol/A^3, as written
			snap->m_bRefStressTensorSet = true;
		} else
			m_IN.pkiprintf_warn( "\nWarning: Stress tensor \"%s\" does not have 9 valid floats.\n\n", value.c_str() );
	// ReadRestartFile() counts the frames without stress tensor in one warning
	//} else if (m_bPredictStress)
	//	m_IN.pkiprintf_warn( "\nWarning: Stress tensor not found in comment line.\n\n" );
	}

	if (GetCommentValue( comment, "frame_index", value )) {
		if (IsValidInteger( value.c_str() ))
			snap->m_iID = atoi( value.c_str() ) - 1;
		else
			m_IN.pkiprintf_warn( "\nWarning: Frame number \"%s\" is not a valid integer.\n\n", value.c_str() );
	} else
		snap->m_iID = -1;

	if (GetCommentValue( comment, "ref_index", value )) {
		if (IsValidInteger( value.c_str() ))
			ref_id = atoi( value.c_str() );
		else
			m_IN.pkiprintf_warn( "\nWarning: Reference frame index \"%s\" is not a valid integer.\n\n", value.c_str() );
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::ReadRestartFile() {

	#ifdef PK_TIMING_LEVEL
		if (m_bTimingNoRestart) // Don't include restart in timing measurements?
			m_IN.m_Timer.DeactivateAllTimers();
	#endif

	PK_TIMER_START_1( XFLARE_ML_ReadRestartFile );

	FILE *a;
	CPKSnapshot_XFlare *snap;
	std::vector<CPKSnapshot_XFlare*> snaparr;
	std::vector<int> ref_ids;
	double t0, t1, t2;
	int z, z2, ret, ref_id;


	t0 = PKGetTime();

	m_IN.pkiprintf( PK_COL_WHITE, "\n\n>>>>>> Restart >>>>>>\n\n" );

	m_IN.pkiprintf( "Reading \"%s\", new frames will be appended to it...\n\n", m_sRestartFileName.c_str() );

	a = fopen( m_sRestartFileName.c_str(), "rb" );

	if (a == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFile(): Error: Could not open \"%s\" for reading.\n\n",
			m_sRestartFileName.c_str() );
		PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );
		#ifdef PK_TIMING_LEVEL
			if (m_bTimingNoRestart) // Switch all timers on again
				m_IN.m_Timer.ActivateAllTimers();
		#endif
		return PK_ERR_FILE_NOT_FOUND;
	}

	/*************************************************************************/

	m_IN.pkiprintf( "(a) Reading...\n" );

	t1 = PKGetTime();

	while (true) {

		snap = CreateSnapshot();

		ret = ReadRestartFrame( a, snap, ref_id );

		if (ret != PK_SUCCESS) {
			delete snap; // not stored in snaparr, free before leaving the loop
			break;
		}

		snaparr.push_back( snap );
		ref_ids.push_back( ref_id );
	}

	fclose( a );

	if (ret != PK_ERR_END_OF_FILE) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFile(): Error: Could not read frame " PK_PF_ST " of \"%s\" (%s).\n\n",
			snaparr.size()+1, m_sRestartFileName.c_str(), PK_GetErrorIDString( ret ) );
		for (z=0;z<(int)snaparr.size();z++)
			delete snaparr[ z ];
		PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );
		#ifdef PK_TIMING_LEVEL
			if (m_bTimingNoRestart) // Switch all timers on again
				m_IN.m_Timer.ActivateAllTimers();
		#endif
		return ret;
	}

	m_IN.pkiprintf( "    Read " PK_PF_ST " frames in %.3f seconds.\n\n", snaparr.size(), PKGetTime()-t1 );

	// One warning for all frames without a label this run trains on
	int n_no_energy = 0, n_no_stress = 0;

	for (z=0;z<(int)snaparr.size();z++) {
		if (!snaparr[ z ]->m_bRefEnergySet)
			n_no_energy++;
		if (!snaparr[ z ]->m_bRefStressTensorSet)
			n_no_stress++;
	}

	if (m_bPredictEnergy && (n_no_energy > 0))
		m_IN.pkiprintf_warn( "\nWarning: %d of " PK_PF_ST " restored frames have no energy, they are trained without energy labels.\n\n",
			n_no_energy, snaparr.size() );

	if (m_bPredictStress && (n_no_stress > 0))
		m_IN.pkiprintf_warn( "\nWarning: %d of " PK_PF_ST " restored frames have no stress tensor, they are trained without stress labels.\n\n",
			n_no_stress, snaparr.size() );

	// No frames parsed: sparse_descriptors was never initialized, so the Kuu/Kuf
	// rebuild below would index empty vectors.
	if (snaparr.empty()) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFile(): Error: No frames could be read from \"%s\".\n\n",
			m_sRestartFileName.c_str() );
		PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );
		#ifdef PK_TIMING_LEVEL
			if (m_bTimingNoRestart) // Switch all timers on again
				m_IN.m_Timer.ActivateAllTimers();
		#endif
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	// The run state, NULL if the state file is missing or does not fit these frames
	CPKDatabase *pstate;
	CPKDatabaseSection *ps = ReadStateFile( pstate, snaparr, ref_ids.back() );

	// The energy labels below need the offset the run trained with
	double offset;
	if ((ps != NULL) && ps->KeyExists( "energy_offset" ) &&
			ps->GetReal( offset, "energy_offset", "CPKModel_XFlare::ReadRestartFile()" )) {
		if (m_bReferenceEnergyOffsetSet && (offset != m_fReferenceEnergyOffset))
			m_IN.pkiprintf_warn( "\nWarning: Using the stored energy offset %f instead of %f.\n\n",
				offset, m_fReferenceEnergyOffset );
		m_fReferenceEnergyOffset = offset;
		m_bReferenceEnergyOffsetSet = true;
	} else if (!m_bReferenceEnergyOffsetSet) {
		for (z=0;z<(int)snaparr.size();z++) {
			if (snaparr[ z ]->m_bRefEnergySet) {
				// Simple heuristic, guessing 70 KJ mol^-1 average attractive interaction energy per atom
				m_fReferenceEnergyOffset = snaparr[ z ]->m_fReferenceEnergy + 70.0*GetSystem()->GetAtomCount();
				m_bReferenceEnergyOffsetSet = true;
				m_IN.pkiprintf( "    Set reference energy offset to %f\n\n", m_fReferenceEnergyOffset );
				break;
			}
		}
	}

	// The unit of the earlier structures.xyz, empty if unknown
	if (ps != NULL)
		ps->GetFlag_Silent( m_sArchiveUnitLast, "archive_unit" );

	// The labels below use the ZBL settings of the input and the bond lengths of the earlier run
	if (ps != NULL) {
		CheckZBLSettings( ps );
		if (m_bZBLRepulsion)
			RestoreZBLBondLengths( ps );
	}

	/*************************************************************************/

	m_IN.pkiprintf( "(b) Restoring the model data...\n\n" );

	t1 = PKGetTime();

	m_IN.pkiprintf( "     Frame    comp_desc   add_envs  add_struc     #envs\n" );
	m_IN.pkiprintf( "    ---------------------------------------------------\n" );

	for (z=0;z<(int)snaparr.size();z++) {

		m_IN.pkiprintf( "     %5d", z+1 );

		snap = snaparr[ z ];

		CXF_Structure *str;

		t2 = PKGetTime(); // comp_desc: start (Structure build: descriptors + neighbor lists)

		if (GetSystem()->IsPeriodic())
			str = new CXF_Structure(
				m_IN,
				snap->m_mCell,
				GetSystem()->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_pImpl->m_oaDescriptors,
				m_bWriteClusters
			);
		else
			str = new CXF_Structure(
				m_IN,
				GetSystem()->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_pImpl->m_oaDescriptors,
				m_bWriteClusters
			);

		m_IN.pkiprintf( "      %7.3f", PKGetTime()-t2 ); // comp_desc: stop

		snap->m_pStructure = (void*)str;

		// The restart file holds the raw reference, the labels use the ZBL settings of this run
		if (m_bZBLRepulsion)
			if (!snap->ComputeZBLForces( false ))
				m_IN.pkiprintf_warn( "\nCPKModel_XFlare::ReadRestartFile(): Warning while computing ZBL forces.\n\n" );

		str->m_forces.Resize( 3*GetSystem()->GetAtomCount() );
		for (z2=0;z2<3*GetSystem()->GetAtomCount();z2++)
			str->m_forces( z2 ) = snap->m_vaReferenceForces[ z2/3 ][ z2%3 ] * m_fUnitFactor;

		if (m_bZBLRepulsion)
			for (z2=0;z2<3*GetSystem()->GetAtomCount();z2++)
				str->m_forces( z2 ) -= snap->m_vaZBLForces[ z2/3 ][ z2%3 ] * m_fUnitFactor;

		// Mirror the AddTrainingStructure: only attach an energy label when energy training is enabled for this run
		if (m_bPredictEnergy && snap->m_bRefEnergySet) {
			str->m_energy.Resize( 1 );
			if (m_bReferenceEnergyOffsetSet)
				str->m_energy( 0 ) = (snap->m_fReferenceEnergy - m_fReferenceEnergyOffset) * m_fUnitFactor;
			else
				str->m_energy( 0 ) = snap->m_fReferenceEnergy * m_fUnitFactor;
			if (m_bZBLRepulsion)
				str->m_energy( 0 ) -= snap->m_fZBLEnergy * m_fUnitFactor;
		} else
			str->m_energy.Clear();

		if (m_bPredictStress && snap->m_bRefStressTensorSet) {
			if (m_bZBLRepulsion)
				StressTensorToLabels( snap->m_mReferenceStressTensor - snap->m_mZBLVirial / str->m_volume, m_fUnitFactor, str->m_stresses );
			else
				StressTensorToLabels( snap->m_mReferenceStressTensor, m_fUnitFactor, str->m_stresses );
		} else
			str->m_stresses.Clear();

		m_oaTrainingStructures.push_back( snap );
		snap->m_bSnapshotKeptForTraining = true;

		t2 = PKGetTime(); // add_env: start (gather + store sparse environments)

		std::vector<std::vector<int> > iaenvs( m_pImpl->m_pSGPModel->m_n_kernels );

		for (z2=0;z2<GetSystem()->GetAtomCount();z2++)
			for (int ikernel=0; ikernel < m_pImpl->m_pSGPModel->m_n_kernels; ikernel++)
				if (bit_check( snap->m_iaEnvsAdded[ z2 ], ikernel+1 ))
					iaenvs[ ikernel ].push_back( z2 );

		//========================================================================

		const bool no_kernel_update = true;

		// Add sparse envs

		// Creates the empty sparse descriptors and index lists on the first frame, returns at once afterwards
		m_pImpl->m_pSGPModel->initialize_sparse_descriptors( *str );

		// Gather clusters with central atom in the given list.
		std::vector<std::vector<std::vector<int> > > indices_1;

		for (int ikernel = 0; ikernel < m_pImpl->m_pSGPModel->m_n_kernels; ikernel++) {

			const int n_types = str->m_descriptors[ ikernel ].m_n_types;
			std::vector<std::vector<int> > indices_2;
			for (int j = 0; j < n_types; j++) {
				const int n_clusters = str->m_descriptors[ ikernel ].m_n_clusters_by_type[ j ];
				std::vector<int> indices_3;
				for (int k = 0; k < n_clusters; k++) {
					const int atom_index_1 = str->m_descriptors[ ikernel ].m_atom_indices[ j ][ k ];
					for (int l = 0; l < (int)iaenvs[ ikernel ].size(); l++) {
						const int atom_index_2 = iaenvs[ ikernel ][ l ];
						if (atom_index_1 == atom_index_2) {
							indices_3.push_back( k );
							break; // A repeated atom must not add the same cluster twice
						}
					}
				}
				indices_2.push_back( indices_3 );
			}
			indices_1.push_back( indices_2 );
		}

		// Store sparse environments.
		for (int i = 0; i < m_pImpl->m_pSGPModel->m_n_kernels; i++) {

			m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ].add_clusters_by_type( str->m_descriptors[ i ], indices_1[ i ] );

			// Recover the atom indices from `indices_1`, in the same per-type order
			// in which the clusters were just appended to sparse_descriptors.
			std::vector<int> added_indices;
			for (int j = 0; j < str->m_descriptors[ i ].m_n_types; j++) {
				for (int k = 0; k < (int)indices_1[ i ][ j ].size(); k++) {
					const int rel_index = indices_1[ i ][ j ][ k ];
					added_indices.push_back( str->m_descriptors[ i ].m_atom_indices[ j ][ rel_index ] );
				}
			}

			m_pImpl->m_pSGPModel->m_sparse_indices[ i ].push_back( added_indices );
		}

		m_IN.pkiprintf( "    %7.3f", PKGetTime()-t2 ); // add_env: stop

		t2 = PKGetTime(); // add_struc: start (add_training_structure)

		// Add training data without kernel update
		m_pImpl->m_pSGPModel->add_training_structure( *str, {-1}, 1.0, 1.0, 1.0, no_kernel_update );

		m_IN.pkiprintf( "    %7.3f     (", PKGetTime()-t2 ); // add_struc: stop
		for (int ikernel=0; ikernel < m_pImpl->m_pSGPModel->m_n_kernels; ikernel++) {
			if (ikernel != 0)
				m_IN.pkiprintf( "," );
			m_IN.pkiprintf( PK_PFN_ST(4), iaenvs[ ikernel ].size() );
		}
		m_IN.pkiprintf( ") / %4d\n", GetSystem()->GetAtomCount() );
	}

	m_IN.pkiprintf( "\n    Added all atom environments in %.3f seconds.\n\n", PKGetTime()-t1 );

	// Restore m_iaEnvsAdded from the last frame
	m_pImpl->m_pSGPModel->m_iaEnvsAdded.assign( snaparr.back()->m_iaEnvsAdded.begin(), snaparr.back()->m_iaEnvsAdded.end() );

	// Restore the stable frame ids from the "ref_index" comment tags, so
	// the indices of frames dropped by CUR remain consistent across restarts.
	bool have_all_ids = true;
	for (z=0;z<(int)snaparr.size();z++)
		if (ref_ids[ z ] < 0) {
			have_all_ids = false;
			break;
		}

	if (have_all_ids) {
		int max_id = -1;
		for (z=0;z<(int)snaparr.size();z++) {
			m_pImpl->m_pSGPModel->m_ref_frame_ids[ z ] = ref_ids[ z ];
			if (ref_ids[ z ] > max_id)
				max_id = ref_ids[ z ];
		}
		m_pImpl->m_pSGPModel->m_frame_id_counter = max_id + 1; // Frames added later continue after the restored ones
	} else
		m_IN.pkiprintf_warn( "\nWarning: Not all frames carry a \"ref_index\" tag, the restored frames are re-numbered from 0.\n\n" );


	m_IN.pkiprintf( "    Forming Kuu kernels...\n" );

	double t_kuu = PKGetTime();

	// Restart Kuu
	for (int i = 0; i < m_pImpl->m_pSGPModel->m_n_kernels; i++) {
		m_pImpl->m_pSGPModel->m_Kuu_kernels[ i ] =
			m_pImpl->m_pSGPModel->m_kernels[ i ]->envs_envs( m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ],
			                                                 m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ],
			                                                 m_pImpl->m_pSGPModel->m_kernels[ i ]->m_kernel_hyperparameters );
		// Required: stack_Kuu()/stack_Kuf() below size Kuu and Kuf from n_sparse,
		// (is 0 on entry: fresh model from Initialize(), untouched by the no_kernel_update adds above).
		m_pImpl->m_pSGPModel->m_n_sparse += m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ].m_n_clusters;
	}

	m_IN.pkiprintf( "    Done (%.5f seconds).\n\n", PKGetTime() - t_kuu );

	m_IN.pkiprintf( "    Stacking Kuu...\n" );

	t_kuu = PKGetTime();

	m_pImpl->m_pSGPModel->stack_Kuu();

	m_IN.pkiprintf( "    Done (%.5f seconds).\n\n", PKGetTime() - t_kuu );


	m_IN.pkiprintf( "    Forming Kuf kernels for " PK_PF_ST " reference structures...",
		m_pImpl->m_pSGPModel->m_training_structures.size() );
	m_IN.pkiprintf( "\n    " );

	double t_kuf = PKGetTime();

	// Restart Kuf
	for (int i_str=0; i_str < (int)m_pImpl->m_pSGPModel->m_training_structures.size(); i_str++) {

		const CXF_Structure *str = m_pImpl->m_pSGPModel->m_training_structures[ i_str ];
		const int n_atoms = str->m_noa;
		const int n_energy = str->m_energy.GetDim();
		// Only the atoms that actually carry force labels, exactly as update_Kuf() does it
		const std::vector<int> & atom_indices = m_pImpl->m_pSGPModel->m_training_atom_indices[ i_str ];
		const int n_force = (int)atom_indices.size() * 3;
		const int n_stress = str->m_stresses.GetDim();
		// Use SparseGP's own label bookkeeping: label_count[ i_str ] is the true
		// starting column of this structure and n_labels the true total width.
		const int n_prev_labels = m_pImpl->m_pSGPModel->m_label_count[ i_str ];

		for (int i = 0; i < m_pImpl->m_pSGPModel->m_n_kernels; i++) {

			const int n_sparse = m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ].m_n_clusters;

			if (i_str == 0)
				m_pImpl->m_pSGPModel->m_Kuf_kernels[ i ].Resize( n_sparse, m_pImpl->m_pSGPModel->m_n_labels );

			CPKLAMatrixD envs_struc_kernels( m_IN );

			#ifdef PK_NDP_FAST_BRANCH
				// A restored frame was never predicted, so there are no dot products to reuse
				if (m_pImpl->m_pSGPModel->m_bBranchTrainFast && CXF_FastPredContext::is_supported( *m_pImpl->m_pSGPModel ))
					envs_struc_kernels = m_pImpl->m_pSGPModel->m_fast_pred.envs_struc_cached(
						*m_pImpl->m_pSGPModel,
						i,
						str->m_descriptors[ i ],
						false /*reuse_dot*/
					);
				else
			#endif
					envs_struc_kernels =
						m_pImpl->m_pSGPModel->m_kernels[ i ]->envs_struc(
							m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ],
							str->m_descriptors[ i ],
							m_pImpl->m_pSGPModel->m_kernels[ i ]->m_kernel_hyperparameters
						);

			m_pImpl->m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_energy, 0, 0, 0, n_prev_labels );
			m_pImpl->m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_stress, 0, 1 + n_atoms * 3, 0, n_prev_labels + n_energy + n_force );

			for (int ta = 0; ta < (int)atom_indices.size(); ta++)
				// if n_energy=0 we can not use n_energy but 1
				m_pImpl->m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, 3, 0, 1 + atom_indices[ ta ] * 3, 0, n_prev_labels + n_energy + ta * 3 );
		}

		m_IN.pkiprintf( "." );
		if (((i_str + 1) % 90) == 0)
			m_IN.pkiprintf( "\n    " );
	}

	m_IN.pkiprintf( "\n" );
	m_IN.pkiprintf( "    Done (%.5f seconds).\n\n", PKGetTime() - t_kuf );


	// Before the solve below, which needs the restored hyperparameters
	if (ps != NULL)
		RestoreState( ps );

	// Frames of the continued run are numbered after the last processed one, which may be an ML step.
	// Without the state, after the last restored one
	int counter = -1;
	if ((ps != NULL) && !ps->GetInteger_Silent( counter, "last_frame_index" )) {
		counter = -1;
		m_IN.pkiprintf_warn( "\nWarning: Last frame index not stored, the frames are numbered after the last reference step.\n\n" );
	}
	if ((counter < 0) && (snaparr.back()->m_iID >= 0))
		counter = snaparr.back()->m_iID + 1;

	if (pstate != NULL)
		delete pstate;

	if (counter >= 0) {
		if ((ret = m_IN.SetSnapshotCounter( counter )) != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFile(): Error: Could not continue the snapshot numbering (%s).\n\n",
				PK_GetErrorIDString( ret ) );
			PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );
			#ifdef PK_TIMING_LEVEL
				if (m_bTimingNoRestart) // Switch all timers on again
					m_IN.m_Timer.ActivateAllTimers();
			#endif
			return ret;
		}
	}


	m_IN.pkiprintf( "    Total number of restored atom environments per type:\n" );

	for (int ikernel=0; ikernel < m_pImpl->m_pSGPModel->m_n_kernels; ikernel++) {
		std::vector<int> iaenvs_kernel;

		GetNumEnvironmentsBySpecies( iaenvs_kernel, ikernel );
		m_IN.pkiprintf( "        Kernel %d:  ", ikernel+1 );
		for (z2=0;z2<GetSystem()->m_iNSpecies;z2++) {
			if (z2 != 0)
				m_IN.pkiprintf ( " , " );
			m_IN.pkiprintf( "%s %4d", GetSystem()->m_saTypes[ z2 ].c_str(), iaenvs_kernel[ z2 ] );
		}
		m_IN.pkiprintf( "\n" );
	}

	m_IN.pkiprintf( "\n" );
	m_IN.pkiprintf( "    Execution time: %.3f seconds.\n\n", PKGetTime()-t1 );

	/*************************************************************************/

	m_IN.pkiprintf( "(c) Re-building model...\n" );

	t1 = PKGetTime();

	if (m_iSolverMethod == XFLARE_SOLVER_QR)
		m_pImpl->m_pSGPModel->update_matrices_QR();
	else if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY_M)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky_M();
	else if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY_C)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky_C();
	else {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFile(): Error: Unknown solver method %d.\n\n",
			m_iSolverMethod );
		PKABORT;
	}

	m_IN.pkiprintf( "    Execution time: %.3f seconds.\n\n", PKGetTime()-t1 );

	/*************************************************************************/

	// New frames are appended to the restart file. The archive and clusters files of the
	// earlier run are continued as well; a missing one is started with the restored frames.
	// The state file is replaced at the next reference step, or at the end of the run after ML steps
	m_bRestartStarted = true;
	m_bStateStarted = true;


	if (m_bWriteArchive) {

		// Units are never mixed in one archive: with another unit, it is backed up and restarted below
		if (FileExists( m_sArchiveFileName.c_str() )) {
			if (m_sArchiveUnitLast.empty())
				m_IN.pkiprintf_warn( "\nWarning: The unit of \"%s\" from the earlier run is unknown, appending in %s.\n\n",
					m_sArchiveFileName.c_str(), m_sArchiveUnit.c_str() );
			else if (!Match( m_sArchiveUnitLast, m_sArchiveUnit )) {
				m_IN.pkiprintf_warn( "\nWarning: \"%s\" from the earlier run is in %s, but archive_unit is %s. Backing it up and starting a new archive using only the frames in the restart file.\n\n",
					m_sArchiveFileName.c_str(), m_sArchiveUnitLast.c_str(), m_sArchiveUnit.c_str() );
				FreeFileName( m_sArchiveFileName.c_str() );
			}
		}

		m_bArchiveStarted = FileExists( m_sArchiveFileName.c_str() );

		if (!m_bArchiveStarted) {
			for (z=0;z<(int)snaparr.size();z++) {
				if ((ret = WriteStructureToArchive( snaparr[ z ] )) != PK_SUCCESS) {
					PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );
					#ifdef PK_TIMING_LEVEL
						if (m_bTimingNoRestart) // Switch all timers on again
							m_IN.m_Timer.ActivateAllTimers();
					#endif
					return ret;
				}
			}
		}
	}


	if (m_bWriteClusters) {

		m_bClustersStarted = FileExists( m_sClustersFileName.c_str() );

		if (!m_bClustersStarted && (((CXF_Structure*)snaparr[ 0 ]->m_pStructure)->m_iaaaClusters.size() > 0)) {
			for (z=0;z<(int)snaparr.size();z++) {
				if ((ret = ExportClusters( snaparr[ z ], m_sClustersFileName.c_str() )) != PK_SUCCESS) {
					PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );
					#ifdef PK_TIMING_LEVEL
						if (m_bTimingNoRestart) // Switch all timers on again
							m_IN.m_Timer.ActivateAllTimers();
					#endif
					return ret;
				}
			}
		}
	}


	m_IN.pkiprintf( "Total restart time: %.3f seconds.\n", PKGetTime()-t0 );

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<<<< Restart <<<<<<\n\n" );

	PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );

	#ifdef PK_TIMING_LEVEL
		if (m_bTimingNoRestart) // Switch all timers on again
			m_IN.m_Timer.ActivateAllTimers();
	#endif

	return PK_SUCCESS;
}




int CPKModel_XFlare::WriteStateFile() {

	PK_TIMER_START_1( XFLARE_ML_WriteStateFile );

	FILE *a;
	int z, z2;
	const std::string tmp = m_sStateFileName + ".tmp";


	// Try to remove leftover tmp file from an earlier run
	remove( tmp.c_str() );

	// Written into a temporary file, which then replaces the state file in one step
	a = fopen( tmp.c_str(), "wb" );

	if (a == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::WriteStateFile(): Error: Unable to write to state file \"%s\".\n\n",
			tmp.c_str() );
		PK_TIMER_STOP_1( XFLARE_ML_WriteStateFile );
		return PK_ERR_ACCESS_DENIED;
	}

	fprintf( a, "# Prokyon run state, belongs to the restart file \"%s\"\n", m_sRestartFileName.c_str() );

	fprintf( a, "<State>\n" );

	// Stamp, checked against the restart file on reading
	fprintf( a, "restart_frames = %d\n", (int)m_oaTrainingStructures.size() );
	fprintf( a, "last_ref_index = %d\n", m_pImpl->m_pSGPModel->m_ref_frame_ids.back() );

	fprintf( a, "atoms = %d\n", GetSystem()->GetAtomCount() );
	fprintf( a, "species = {" );
	for (z=0;z<GetSystem()->m_iNSpecies;z++)
		fprintf( a, "%s \"%s\"", (z == 0) ? "" : ",", GetSystem()->m_saTypes[ z ].c_str() );
	fprintf( a, " }\n" );

	fprintf( a, "total_ref_steps = %d\n", m_iRefSteps );

	// The frame_index of the last processed snapshot, which may be an ML step
	fprintf( a, "last_frame_index = %d\n", m_IN.GetSnapshotCounter() );

	if (m_bReferenceEnergyOffsetSet)
		fprintf( a, "energy_offset = %.16e\n", m_fReferenceEnergyOffset );

	// A restart with another unit starts a new structures.xyz.
	// Without the archive, the unit of the earlier one is kept
	if (m_bWriteArchive)
		fprintf( a, "archive_unit = %s\n", m_sArchiveUnit.c_str() );
	else if (!m_sArchiveUnitLast.empty())
		fprintf( a, "archive_unit = %s\n", m_sArchiveUnitLast.c_str() );

	// The ZBL settings the labels were built with
	fprintf( a, "zbl_repulsion = %s\n", m_bZBLRepulsion ? "true" : "false" );
	fprintf( a, "zbl_alpha = %.16e\n", m_fZBLAlpha );
	if (m_bZBLRepulsion)
		CPKDatabase::WriteRealList( a, "zbl_bond_lengths", m_faZBLBondLengths );

	// The first frame of the run, so a restart adapts the ZBL bond lengths and the Agnesi r0 to the same distances
	if (!m_faClosestDistances.empty())
		CPKDatabase::WriteRealList( a, "closest_distances", m_faClosestDistances );

	// Kernel hyperparameters, then the noises E, F, S
	CPKDatabase::WriteRealList( a, "hyps", m_pImpl->m_pSGPModel->m_hyperparameters );

	for (z=0;z<KernelCount();z++) {
		fprintf( a, "<Kernel>\n" );
		fprintf( a, "n_hyps = %d\n", (int)m_pImpl->m_pSGPModel->m_kernels[ z ]->m_kernel_hyperparameters.size() );
		if (z < (int)m_pImpl->m_pSGPModel->m_CUR_buffer.size())
			CPKDatabase::WriteIntegerList( a, "cur_buffer", m_pImpl->m_pSGPModel->m_CUR_buffer[ z ] );
		// The settings this kernel was trained with, in the layout of the input file
		const CPKXFlareKernelFingerprint & fp = m_oaKernelFingerprints[ z ];
		fprintf( a, "type = %s\n", fp.m_sKernelType.c_str() );
		fprintf( a, "power = %d\n", fp.m_iKernelPower );
		fprintf( a, "<Descriptor>\n" );
		fprintf( a, "type = %s\n", fp.m_sDescriptorType.c_str() );
		fprintf( a, "nbas_rad_mode = %s\n", fp.m_sNBasRadMode.c_str() );
		CPKDatabase::WriteIntegerList( a, "nbas_rad", fp.m_iaNBasRad );
		fprintf( a, "lmax = %d\n", fp.m_iLMax );
		fprintf( a, "cutoff_mode = %s\n", fp.m_sCutoffMode.c_str() );
		CPKDatabase::WriteRealList( a, "cutoff", fp.m_faCutoff );
		fprintf( a, "radial_basis = %s\n", fp.m_sRadialBasis.c_str() );
		fprintf( a, "agnesi_p = %.16e\n", fp.m_fAgnesiP );
		fprintf( a, "agnesi_q = %.16e\n", fp.m_fAgnesiQ );
		CPKDatabase::WriteRealList( a, "agnesi_mindist_matrix", fp.m_faAgnesiMinDistMatrix );
		CPKDatabase::WriteRealList( a, "agnesi_r0_matrix", fp.m_faAgnesiR0Matrix );
		fprintf( a, "cutoff_function = %s\n", fp.m_sCutoffFunction.c_str() );
		fprintf( a, "cutoff_polynomial_expo = %d\n", fp.m_iCutoffPolynomialExpo );
		fprintf( a, "cutoff_rh_alpha = %.16e\n", fp.m_fCutoffRHAlpha );
		fprintf( a, "cutoff_rh_k = %.16e\n", fp.m_fCutoffRHK );
		fprintf( a, "</Descriptor>\n" );
		fprintf( a, "</Kernel>\n" );
	}

	// Oldest first, as they are fed to the selectors and the trigger on reading
	fprintf( a, "<History>\n" );
	for (z=m_oaHistoryFrames.GetEntries()-1;z>=0;z--) {
		const CPKXFlareHistoryFrame & frame = m_oaHistoryFrames.Get( z );
		fprintf( a, "<Frame>\n" );
		CPKDatabase::WriteRealList( a, "error", frame.m_faRealError );
		for (z2=0;z2<(int)frame.m_faaLocalUncertainty.size();z2++) {
			fprintf( a, "<Kernel>\n" );
			CPKDatabase::WriteRealList( a, "local", frame.m_faaLocalUncertainty[ z2 ] );
			fprintf( a, "</Kernel>\n" );
		}
		fprintf( a, "</Frame>\n" );
	}
	fprintf( a, "</History>\n" );

	m_pTrigger->WriteState( a );

	fprintf( a, "</State>\n" );

	fclose( a );

	// A file from an earlier run is backed up once
	if (!m_bStateStarted) {
		FreeFileName( m_sStateFileName.c_str() );
		m_bStateStarted = true;
	}

	int ret = RenameFileReplace( tmp.c_str(), m_sStateFileName.c_str() );

	if (ret == PK_SUCCESS)
		m_bStateOutdated = false;

	PK_TIMER_STOP_1( XFLARE_ML_WriteStateFile );

	return ret;
}




CPKDatabaseSection* CPKModel_XFlare::ReadStateFile( CPKDatabase *& pdb, const std::vector<CPKSnapshot_XFlare*> & snaparr,
		int ref_id_last ) {

	PK_TIMER_START_1( XFLARE_ML_ReadStateFile );

	const char *fname = "CPKModel_XFlare::ReadStateFile()";
	const char *reason;
	CPKDatabaseSection *ps;
	const CPKDatabaseEntry *pe;
	int z, frames, last_ref_index, atoms;


	pdb = NULL;

	if (!FileExists( m_sStateFileName.c_str() )) {
		m_IN.pkiprintf_warn( "\nWarning: State file \"%s\" not found, restarting from the frames only.\n\n",
			m_sStateFileName.c_str() );
		PK_TIMER_STOP_1( XFLARE_ML_ReadStateFile );
		return NULL;
	}

	pdb = new CPKDatabase();

	ps = NULL;
	if (pdb->ReadFile( m_sStateFileName.c_str() ) && (pdb->GetRootSection() != NULL))
		ps = pdb->GetRootSection()->GetNextSubsectionByName( "State" );

	reason = NULL;

	if (ps == NULL)
		reason = "it could not be read";
	else if (!ps->GetInteger( frames, "restart_frames", fname ) || !ps->GetInteger( last_ref_index, "last_ref_index", fname ) ||
			!ps->GetInteger( atoms, "atoms", fname ) || !ps->KeyExists( "species" ))
		reason = "entries are missing";
	else if ((frames != (int)snaparr.size()) || (last_ref_index != ref_id_last))
		reason = "it was written for other frames";
	else if (atoms != GetSystem()->GetAtomCount())
		reason = "the atom count differs";
	else {
		// The species, in the order of the system
		pe = ps->GetNextEntryByKey( "species" );
		if ((pe->GetType() != PK_DATABASE_TYPE_LIST) || ((int)pe->GetListSize() != GetSystem()->m_iNSpecies))
			reason = "the species differ";
		else
			for (z=0;z<GetSystem()->m_iNSpecies;z++)
				if ((pe->GetListEntry( z )->GetType() != PK_DATABASE_TYPE_STRING) ||
						(GetSystem()->m_saTypes[ z ] != pe->GetListEntry( z )->GetString())) {
					reason = "the species differ";
					break;
				}
	}

	if (reason != NULL) {
		m_IN.pkiprintf_warn( "\nWarning: State file \"%s\" does not fit the restart file (%s), restarting from the frames only.\n\n",
			m_sStateFileName.c_str(), reason );
		delete pdb;
		pdb = NULL;
		PK_TIMER_STOP_1( XFLARE_ML_ReadStateFile );
		return NULL;
	}

	PK_TIMER_STOP_1( XFLARE_ML_ReadStateFile );

	return ps;
}




void CPKModel_XFlare::RestoreState( CPKDatabaseSection *ps ) {

	PK_TIMER_START_1( XFLARE_ML_RestoreState );

	const char *fname = "CPKModel_XFlare::RestoreState()";
	CPKDatabaseSection *pk, *ph, *pf;
	std::vector<std::vector<double> > aaloc;
	std::vector<double> hyps, realerr;
	std::vector<int> ia;
	double t0;
	int z, n;
	bool kernels_fit, frame_fits;


	t0 = PKGetTime();

	m_IN.pkiprintf( "    Restoring the run state from \"%s\"...\n", m_sStateFileName.c_str() );

	if (!ps->GetInteger( m_iRefSteps, "total_ref_steps", fname ))
		m_IN.pkiprintf_warn( "\nWarning: Reference step count not restored.\n\n" );

	// The hyperparameters and the per-kernel parts need the same kernels
	kernels_fit = (ps->GetSubsectionCountByName( "Kernel" ) == KernelCount());

	pk = NULL;
	for (z=0;kernels_fit && (z<KernelCount());z++) {
		pk = ps->GetNextSubsectionByName( "Kernel", pk );
		if (!pk->GetInteger( n, "n_hyps", fname ) || (n != (int)m_pImpl->m_pSGPModel->m_kernels[ z ]->m_kernel_hyperparameters.size()))
			kernels_fit = false;
	}

	if (!kernels_fit) {
		m_IN.pkiprintf_warn( "\nWarning: The stored state does not fit the kernels, keeping the input hyperparameters.\n\n" );
	} else {

		if (ps->GetRealList( hyps, "hyps", fname ) && (hyps.size() == m_pImpl->m_pSGPModel->m_hyperparameters.size())) {
			// Same path as the hyperparameter optimization: rescales Kuu and Kuf, rebuilds the noise vector
			m_pImpl->m_pSGPModel->set_hyperparameters( hyps );
			m_IN.pkiprintf( "        Hyperparameters:" );
			for (z=0;z<(int)hyps.size();z++)
				m_IN.pkiprintf( " %g", hyps[ z ] );
			m_IN.pkiprintf( "\n" );
		} else
			m_IN.pkiprintf_warn( "\nWarning: Hyperparameters not restored, keeping the input values.\n\n" );

		pk = NULL;
		for (z=0;z<KernelCount();z++) {

			pk = ps->GetNextSubsectionByName( "Kernel", pk );

			if (pk->GetIntegerList( ia, "cur_buffer", fname ) && (z < (int)m_pImpl->m_pSGPModel->m_CUR_buffer.size()) &&
					(ia.size() == m_pImpl->m_pSGPModel->m_CUR_buffer[ z ].size()))
				m_pImpl->m_pSGPModel->m_CUR_buffer[ z ] = ia;
			else
				m_IN.pkiprintf_warn( "\nWarning: CUR buffer of kernel %d not restored.\n\n", z+1 );

			CheckKernelFingerprint( pk, z );
		}

		// The selectors and the trigger rebuild their histories from the stored frames, fed oldest first
		aaloc.resize( KernelCount() );

		n = 0;
		ph = ps->GetNextSubsectionByName( "History" );
		pf = NULL;
		while ((ph != NULL) && ((pf = ph->GetNextSubsectionByName( "Frame", pf )) != NULL)) {

			frame_fits = pf->GetRealList( realerr, "error", fname ) && ((int)realerr.size() == AtomCount()) &&
				(pf->GetSubsectionCountByName( "Kernel" ) == KernelCount());

			pk = NULL;
			for (z=0;frame_fits && (z<KernelCount());z++) {
				pk = pf->GetNextSubsectionByName( "Kernel", pk );
				frame_fits = pk->GetRealList( aaloc[ z ], "local", fname ) && ((int)aaloc[ z ].size() == AtomCount());
			}

			if (!frame_fits) {
				m_IN.pkiprintf_warn( "\nWarning: History frame %d does not fit, only the %d frames before it were restored.\n\n",
					n+1, n );
				break;
			}

			for (z=0;z<KernelCount();z++)
				m_oaSelectors[ z ]->ProcessReferenceFrame( &realerr, &aaloc[ z ], NULL, NULL );

			m_pTrigger->ProcessReferenceFrame( &realerr, &aaloc, NULL, NULL );

			m_oaHistoryFrames.Push( CPKXFlareHistoryFrame( aaloc, realerr ) );

			n++;
		}

		m_IN.pkiprintf( "        Number of history frames: %d\n", n );

		// After the replay, which resets the trigger as on every reference step
		m_pTrigger->RestoreState( ps->GetNextSubsectionByName( "Trigger" ) );
	}

	m_IN.pkiprintf( "    Done (%.5f seconds).\n\n", PKGetTime() - t0 );

	PK_TIMER_STOP_1( XFLARE_ML_RestoreState );
}




void CPKModel_XFlare::CheckKernelFingerprint( CPKDatabaseSection *pk, int ikernel ) {

	const CPKXFlareKernelFingerprint & fp = m_oaKernelFingerprints[ ikernel ];
	CPKDatabaseSection *pd;
	std::vector<std::string> sadiff;
	std::vector<double> fa;
	std::vector<int> ia;
	std::string ts;
	char buf[ 1024 ];
	double tf;
	int z, ti;


	// One line per setting that differs; a missing entry counts as differing
	if (!pk->GetFlag_Silent( ts, "type" ))
		sadiff.push_back( "kernel type: not stored" );
	else if (!Match( ts, fp.m_sKernelType.c_str() )) {
		snprintf( buf, sizeof(buf), "kernel type: %s in the state file, %s in the input", ts.c_str(), fp.m_sKernelType.c_str() );
		sadiff.push_back( buf );
	}

	if (!pk->GetInteger_Silent( ti, "power" ))
		sadiff.push_back( "power: not stored" );
	else if (ti != fp.m_iKernelPower) {
		snprintf( buf, sizeof(buf), "power: %d in the state file, %d in the input", ti, fp.m_iKernelPower );
		sadiff.push_back( buf );
	}

	pd = pk->GetNextSubsectionByName( "Descriptor" );

	if (pd == NULL)
		sadiff.push_back( "descriptor: not stored" );
	else {

		if (!pd->GetFlag_Silent( ts, "type" ))
			sadiff.push_back( "descriptor type: not stored" );
		else if (!Match( ts, fp.m_sDescriptorType.c_str() )) {
			snprintf( buf, sizeof(buf), "descriptor type: %s in the state file, %s in the input", ts.c_str(), fp.m_sDescriptorType.c_str() );
			sadiff.push_back( buf );
		}

		if (!pd->GetFlag_Silent( ts, "nbas_rad_mode" ))
			sadiff.push_back( "nbas_rad_mode: not stored" );
		else if (!Match( ts, fp.m_sNBasRadMode.c_str() )) {
			snprintf( buf, sizeof(buf), "nbas_rad_mode: %s in the state file, %s in the input", ts.c_str(), fp.m_sNBasRadMode.c_str() );
			sadiff.push_back( buf );
		}

		if (!pd->GetIntegerList_Silent( ia, "nbas_rad" ))
			sadiff.push_back( "nbas_rad: not stored" );
		else if (ia != fp.m_iaNBasRad) {
			ts = "nbas_rad: {";
			for (z=0;z<(int)ia.size();z++) {
				snprintf( buf, sizeof(buf), "%s %d", (z == 0) ? "" : ",", ia[ z ] );
				ts += buf;
			}
			ts += " } in the state file, {";
			for (z=0;z<(int)fp.m_iaNBasRad.size();z++) {
				snprintf( buf, sizeof(buf), "%s %d", (z == 0) ? "" : ",", fp.m_iaNBasRad[ z ] );
				ts += buf;
			}
			ts += " } in the input";
			sadiff.push_back( ts );
		}

		if (!pd->GetInteger_Silent( ti, "lmax" ))
			sadiff.push_back( "lmax: not stored" );
		else if (ti != fp.m_iLMax) {
			snprintf( buf, sizeof(buf), "lmax: %d in the state file, %d in the input", ti, fp.m_iLMax );
			sadiff.push_back( buf );
		}

		if (!pd->GetFlag_Silent( ts, "cutoff_mode" ))
			sadiff.push_back( "cutoff_mode: not stored" );
		else if (!Match( ts, fp.m_sCutoffMode.c_str() )) {
			snprintf( buf, sizeof(buf), "cutoff_mode: %s in the state file, %s in the input", ts.c_str(), fp.m_sCutoffMode.c_str() );
			sadiff.push_back( buf );
		}

		if (!pd->GetRealList_Silent( fa, "cutoff" ))
			sadiff.push_back( "cutoff: not stored" );
		else if (fa != fp.m_faCutoff) {
			ts = "cutoff: {";
			for (z=0;z<(int)fa.size();z++) {
				snprintf( buf, sizeof(buf), "%s %g", (z == 0) ? "" : ",", fa[ z ] );
				ts += buf;
			}
			ts += " } in the state file, {";
			for (z=0;z<(int)fp.m_faCutoff.size();z++) {
				snprintf( buf, sizeof(buf), "%s %g", (z == 0) ? "" : ",", fp.m_faCutoff[ z ] );
				ts += buf;
			}
			ts += " } in the input";
			sadiff.push_back( ts );
		}

		if (!pd->GetFlag_Silent( ts, "radial_basis" ))
			sadiff.push_back( "radial_basis: not stored" );
		else if (!Match( ts, fp.m_sRadialBasis.c_str() )) {
			snprintf( buf, sizeof(buf), "radial_basis: %s in the state file, %s in the input", ts.c_str(), fp.m_sRadialBasis.c_str() );
			sadiff.push_back( buf );
		}

		// Only used by the Agnesi basis
		if (Match( fp.m_sRadialBasis.c_str(), "agnesi" )) {

			if (!pd->GetReal_Silent( tf, "agnesi_p" ))
				sadiff.push_back( "agnesi_p: not stored" );
			else if (tf != fp.m_fAgnesiP) {
				snprintf( buf, sizeof(buf), "agnesi_p: %g in the state file, %g in the input", tf, fp.m_fAgnesiP );
				sadiff.push_back( buf );
			}

			if (!pd->GetReal_Silent( tf, "agnesi_q" ))
				sadiff.push_back( "agnesi_q: not stored" );
			else if (tf != fp.m_fAgnesiQ) {
				snprintf( buf, sizeof(buf), "agnesi_q: %g in the state file, %g in the input", tf, fp.m_fAgnesiQ );
				sadiff.push_back( buf );
			}

			// The manual overrides, n x n row-major, -1 = automatic
			if (!pd->GetRealList_Silent( fa, "agnesi_mindist_matrix" ))
				sadiff.push_back( "agnesi_mindist_matrix: not stored" );
			else if (fa != fp.m_faAgnesiMinDistMatrix) {
				ts = "agnesi_mindist_matrix: {";
				for (z=0;z<(int)fa.size();z++) {
					snprintf( buf, sizeof(buf), "%s %g", (z == 0) ? "" : ",", fa[ z ] );
					ts += buf;
				}
				ts += " } in the state file, {";
				for (z=0;z<(int)fp.m_faAgnesiMinDistMatrix.size();z++) {
					snprintf( buf, sizeof(buf), "%s %g", (z == 0) ? "" : ",", fp.m_faAgnesiMinDistMatrix[ z ] );
					ts += buf;
				}
				ts += " } in the input";
				sadiff.push_back( ts );
			}

			if (!pd->GetRealList_Silent( fa, "agnesi_r0_matrix" ))
				sadiff.push_back( "agnesi_r0_matrix: not stored" );
			else if (fa != fp.m_faAgnesiR0Matrix) {
				ts = "agnesi_r0_matrix: {";
				for (z=0;z<(int)fa.size();z++) {
					snprintf( buf, sizeof(buf), "%s %g", (z == 0) ? "" : ",", fa[ z ] );
					ts += buf;
				}
				ts += " } in the state file, {";
				for (z=0;z<(int)fp.m_faAgnesiR0Matrix.size();z++) {
					snprintf( buf, sizeof(buf), "%s %g", (z == 0) ? "" : ",", fp.m_faAgnesiR0Matrix[ z ] );
					ts += buf;
				}
				ts += " } in the input";
				sadiff.push_back( ts );
			}
		}

		if (!pd->GetFlag_Silent( ts, "cutoff_function" ))
			sadiff.push_back( "cutoff_function: not stored" );
		else if (!Match( ts, fp.m_sCutoffFunction.c_str() )) {
			snprintf( buf, sizeof(buf), "cutoff_function: %s in the state file, %s in the input", ts.c_str(), fp.m_sCutoffFunction.c_str() );
			sadiff.push_back( buf );
		}

		// Only the parameters of the cutoff function in the input
		if (Match( fp.m_sCutoffFunction.c_str(), "polynomial" )) {

			if (!pd->GetInteger_Silent( ti, "cutoff_polynomial_expo" ))
				sadiff.push_back( "cutoff_polynomial_expo: not stored" );
			else if (ti != fp.m_iCutoffPolynomialExpo) {
				snprintf( buf, sizeof(buf), "cutoff_polynomial_expo: %d in the state file, %d in the input", ti, fp.m_iCutoffPolynomialExpo );
				sadiff.push_back( buf );
			}

		} else if (Match( fp.m_sCutoffFunction.c_str(), "rational_hermite" )) {

			if (!pd->GetReal_Silent( tf, "cutoff_rh_alpha" ))
				sadiff.push_back( "cutoff_rh_alpha: not stored" );
			else if (tf != fp.m_fCutoffRHAlpha) {
				snprintf( buf, sizeof(buf), "cutoff_rh_alpha: %g in the state file, %g in the input", tf, fp.m_fCutoffRHAlpha );
				sadiff.push_back( buf );
			}

			if (!pd->GetReal_Silent( tf, "cutoff_rh_k" ))
				sadiff.push_back( "cutoff_rh_k: not stored" );
			else if (tf != fp.m_fCutoffRHK) {
				snprintf( buf, sizeof(buf), "cutoff_rh_k: %g in the state file, %g in the input", tf, fp.m_fCutoffRHK );
				sadiff.push_back( buf );
			}
		}
	}

	if (sadiff.size() == 0)
		return;

	m_IN.pkiprintf_warn( "\n    Warning: The settings of kernel %d differ from the state file, using the input settings:\n",
		ikernel+1 );
	for (z=0;z<(int)sadiff.size();z++)
		m_IN.pkiprintf_warn( "        %s\n", sadiff[ z ].c_str() );
	m_IN.pkiprintf_warn( "\n" );
}




void CPKModel_XFlare::CheckZBLSettings( CPKDatabaseSection *ps ) {

	std::vector<std::string> sadiff;
	char buf[ 1024 ];
	double tf;
	bool tb;
	int z;


	// One line per setting that differs; a missing entry counts as differing
	if (!ps->GetBoolean_Silent( tb, "zbl_repulsion" ))
		sadiff.push_back( "zbl_repulsion: not stored" );
	else if (tb != m_bZBLRepulsion) {
		snprintf( buf, sizeof(buf), "zbl_repulsion: %s in the state file, %s in the input",
			tb ? "true" : "false", m_bZBLRepulsion ? "true" : "false" );
		sadiff.push_back( buf );
	} else if (m_bZBLRepulsion) { // alpha matters only when both runs use ZBL
		if (!ps->GetReal_Silent( tf, "zbl_alpha" ))
			sadiff.push_back( "zbl_alpha: not stored" );
		else if (tf != m_fZBLAlpha) {
			snprintf( buf, sizeof(buf), "zbl_alpha: %g in the state file, %g in the input", tf, m_fZBLAlpha );
			sadiff.push_back( buf );
		}
	}

	if (sadiff.size() == 0)
		return;

	m_IN.pkiprintf_warn( "\n    Warning: The ZBL settings differ from the state file, using the input settings:\n" );
	for (z=0;z<(int)sadiff.size();z++)
		m_IN.pkiprintf_warn( "        %s\n", sadiff[ z ].c_str() );
	m_IN.pkiprintf_warn( "\n" );
}




void CPKModel_XFlare::RestoreZBLBondLengths( CPKDatabaseSection *ps ) {

	const int n = m_SYS.m_iNSpecies;
	std::vector<double> fa;


	if (!ps->GetRealList_Silent( fa, "zbl_bond_lengths" ) || ((int)fa.size() != n*n)) {
		m_IN.pkiprintf_warn( "\n    Warning: ZBL bond lengths not restored, using the ones adapted to this run.\n\n" );
		return;
	}

	// The input overrides apply, as the input alpha does
	for (int zr=0;zr<n;zr++) {
		for (int zc=zr;zc<n;zc++) {
			const double tval = m_mZBLManualBondLengths( zr, zc );
			if ((tval < 0) || (m_SYS.m_iaTypeOrd[ zr ] < 0) || (m_SYS.m_iaTypeOrd[ zc ] < 0))
				continue;
			if (fa[ zr*n + zc ] != tval)
				m_IN.pkiprintf_warn( "\n    Warning: The %s - %s ZBL bond length differs from the state file (%.3f), using the input value %.3f.\n",
					m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str(), fa[ zr*n + zc ], tval );
			fa[ zr*n + zc ] = tval;
			fa[ zc*n + zr ] = tval;
		}
	}

	if (fa == m_faZBLBondLengths)
		return;

	m_faZBLBondLengths = fa;

	// The input alpha applies, as for the adapted bond lengths
	CPKLAMatrixD bondlenmatrix( m_IN, n, n );

	for (int zr=0;zr<n;zr++)
		for (int zc=0;zc<n;zc++)
			bondlenmatrix( zr, zc ) = m_faZBLBondLengths[ zr*n + zc ] * m_fZBLAlpha;

	m_SYS.m_pZBLEngine->SetBondLenMatrix( bondlenmatrix );

	m_IN.pkiprintf( "\n    Using the ZBL bond lengths of the earlier run instead of the ones adapted to this run.\n" );

	PrintZBLCutoffs();

	m_IN.pkiprintf( "\n" );
}




void CPKModel_XFlare::RestorePreviewClosestDistances() {

	const int n = m_SYS.m_iNSpecies;
	const std::string fname = m_IN.GetOutputFileName( "prokyon.state" );
	const CPKDatabaseEntry *pe;
	std::vector<double> fa;
	CPKDatabase db;
	CPKDatabaseSection *ps;
	bool fits;


	// Without a state file, ReadRestartFile() reports it
	if (!FileExists( fname.c_str() ))
		return;

	ps = NULL;
	if (db.ReadFile( fname.c_str() ) && (db.GetRootSection() != NULL))
		ps = db.GetRootSection()->GetNextSubsectionByName( "State" );

	// The species, in the order of the system, as in ReadStateFile()
	fits = (ps != NULL) && ps->KeyExists( "species" );
	if (fits) {
		pe = ps->GetNextEntryByKey( "species" );
		if ((pe->GetType() != PK_DATABASE_TYPE_LIST) || ((int)pe->GetListSize() != n))
			fits = false;
		else
			for (int z=0;z<n;z++)
				if ((pe->GetListEntry( z )->GetType() != PK_DATABASE_TYPE_STRING) ||
						(m_SYS.m_saTypes[ z ] != pe->GetListEntry( z )->GetString())) {
					fits = false;
					break;
				}
	}

	if (!fits || !ps->GetRealList_Silent( fa, "closest_distances" ) || ((int)fa.size() != n*n)) {
		m_IN.pkiprintf_warn( "\n    Warning: Closest distances of the earlier run's first frame not restored, using this run's first frame.\n\n" );
		return;
	}

	for (int zr=0;zr<n;zr++)
		for (int zc=0;zc<n;zc++)
			m_pPreviewSnapshot->m_faaClosestSpeciesDistance[ zr ][ zc ] = fa[ zr*n + zc ];

	m_IN.pkiprintf( "    Using the closest distances of the earlier run's first frame from \"%s\".\n", fname.c_str() );
}




void CPKModel_XFlare::PrintZBLCutoffs() {

	const int n = m_SYS.m_iNSpecies;


	m_IN.pkiprintf( "\n  ZBL cutoffs in use (adapted bond lengths times alpha):\n\n" );

	m_IN.pkiprintf( "    %-4s", "" );
	for (int zc=0;zc<n;zc++)
		m_IN.pkiprintf( "%8s", m_SYS.m_saTypes[ zc ].c_str() );
	m_IN.pkiprintf( "\n" );

	for (int zr=0;zr<n;zr++) {
		m_IN.pkiprintf( "    %-4s", m_SYS.m_saTypes[ zr ].c_str() );
		for (int zc=0;zc<n;zc++) {
			if ((m_SYS.m_iaTypeOrd[ zr ] < 0) || (m_SYS.m_iaTypeOrd[ zc ] < 0) || (m_faZBLBondLengths[ zr*n + zc ] <= 0))
				m_IN.pkiprintf( "%8s", "-" );
			else
				m_IN.pkiprintf( "%8.3f", m_faZBLBondLengths[ zr*n + zc ] * m_fZBLAlpha );
		}
		m_IN.pkiprintf( "\n" );
	}
}




int CPKModel_XFlare::SetHyperparameters( const std::vector<double> & hyps ) {

	m_pImpl->m_pSGPModel->set_hyperparameters( hyps );

	if (m_iSolverMethod == XFLARE_SOLVER_QR)
		m_pImpl->m_pSGPModel->update_matrices_QR( true /* silent */ );
	else if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY_M)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky_M( true /* silent */ );
	else if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY_C)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky_C( true /* silent */ );
	else {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetHyperparameters(): Error: Unknown solver method %d.\n\n",
			m_iSolverMethod );
		PKABORT;
	}

	return PK_SUCCESS;
}




void CPKModel_XFlare::PrintDescriptorStatistics( const CPKSnapshot_XFlare *psnap ) {

	m_IN.pkiprintf( PK_COL_WHITE, "\n>>>> Descriptor Statistics >>>>\n\n" );

	CXF_Structure *pstr = (CXF_Structure*)psnap->m_pStructure;

	m_IN.pkiprintf( "    ID |            Kernel Type |  Desc. Type |      Radial Basis |    Cutoff Function | Max. Cutoff |  Num. Desc. |  Avg. Nb.s / Atom\n" );
	m_IN.pkiprintf( "  -----|------------------------|-------------|-------------------|--------------------|-------------|-------------|------------------\n" );

	for (int z=0;z<(int)m_pImpl->m_pSGPModel->m_oaDescriptors.size();z++) {

		const CXF_DescriptorValues & pdv = pstr->m_descriptors[ z ];

		int nbtot = 0;

		for (int z2=0;z2<(int)pdv.m_n_neighbors_by_type.size();z2++)
			nbtot += pdv.m_n_neighbors_by_type[ z2 ];

		// Radial basis and cutoff function of the B descriptors (B2_Norm derives from B2)
		const CXF_Descriptor *pd = m_pImpl->m_pSGPModel->m_oaDescriptors[ z ];
		const std::string *radial_basis = NULL, *cutoff_function = NULL;
		const std::vector<double> *cutoff_hyps = NULL;
		const CXF_AgnesiParams *pagnesi = NULL;

		if (strcmp_nocase( pd->m_descriptor_name.c_str(), "B1" ) == 0) {
			const CXF_B1 *pdesc = (const CXF_B1*)pd;
			radial_basis = &pdesc->m_radial_basis;
			cutoff_function = &pdesc->m_cutoff_function;
			cutoff_hyps = &pdesc->m_cutoff_hyps;
			pagnesi = &pdesc->m_agnesi_params;
		} else if ((strcmp_nocase( pd->m_descriptor_name.c_str(), "B2" ) == 0) ||
				(strcmp_nocase( pd->m_descriptor_name.c_str(), "B2_Norm" ) == 0)) {
			const CXF_B2 *pdesc = (const CXF_B2*)pd;
			radial_basis = &pdesc->m_radial_basis;
			cutoff_function = &pdesc->m_cutoff_function;
			cutoff_hyps = &pdesc->m_cutoff_hyps;
			pagnesi = &pdesc->m_agnesi_params;
		} else if (strcmp_nocase( pd->m_descriptor_name.c_str(), "B2_Simple" ) == 0) {
			const CXF_B2_Simple *pdesc = (const CXF_B2_Simple*)pd;
			radial_basis = &pdesc->m_radial_basis;
			cutoff_function = &pdesc->m_cutoff_function;
			cutoff_hyps = &pdesc->m_cutoff_hyps;
			pagnesi = &pdesc->m_agnesi_params;
		} else if (strcmp_nocase( pd->m_descriptor_name.c_str(), "B3" ) == 0) {
			const CXF_B3 *pdesc = (const CXF_B3*)pd;
			radial_basis = &pdesc->m_radial_basis;
			cutoff_function = &pdesc->m_cutoff_function;
			cutoff_hyps = &pdesc->m_cutoff_hyps;
			pagnesi = &pdesc->m_agnesi_params;
		}

		char rbasis[ 32 ], cfunc[ 32 ];

		if (radial_basis == NULL)
			strcpy( rbasis, "" );
		else if (strcmp_nocase( radial_basis->c_str(), "chebyshev" ) == 0)
			strcpy( rbasis, "Chebyshev" );
		else if (strcmp_nocase( radial_basis->c_str(), "chebyshev_agnesi" ) == 0)
			snprintf( rbasis, sizeof(rbasis), "Agnesi(%.2f,%.2f)", pagnesi->p, pagnesi->q );
		else
			strcpy( rbasis, "Unknown" );

		if (cutoff_function == NULL)
			strcpy( cfunc, "" );
		else if (strcmp_nocase( cutoff_function->c_str(), "quadratic" ) == 0)
			strcpy( cfunc, "Quadratic" );
		else if (strcmp_nocase( cutoff_function->c_str(), "polynomial" ) == 0)
			snprintf( cfunc, sizeof(cfunc), "Polynomial (p=%d)", (int)(*cutoff_hyps)[ 0 ] );
		else if (strcmp_nocase( cutoff_function->c_str(), "rational_hermite" ) == 0)
			snprintf( cfunc, sizeof(cfunc), "RH a=%.3f k=%.3f", (*cutoff_hyps)[ 0 ], (*cutoff_hyps)[ 1 ] );
		else
			strcpy( cfunc, "Unknown" );


		m_IN.pkiprintf(
			"    %2d | %22s | %11s | %17s | %18s | %11.3f | %11d |  %7.2f",
			z+1,
			m_pImpl->m_pSGPModel->m_kernels[ z ]->m_kernel_name.c_str(),
			m_pImpl->m_pSGPModel->m_oaDescriptors[ z ]->m_descriptor_name.c_str(),
			rbasis,
			cfunc,
			m_pImpl->m_pSGPModel->m_oaDescriptors[ z ]->max_cutoff(),
			pdv.m_n_descriptors,
			(double)nbtot / pdv.m_n_atoms
		);

		m_IN.pkiprintf( "   (" );

		for (int z2=0;z2<(int)pdv.m_n_neighbors_by_type.size();z2++) {
			if (z2 != 0)
				m_IN.pkiprintf( "," );
			m_IN.pkiprintf(
				" %s:%5.1f",
				m_IN.GetSystem()->m_saTypes[ z2 ].c_str(),
				(double)pdv.m_n_neighbors_by_type[ z2 ] / pdv.m_n_clusters_by_type[ z2 ]
			);
		}

		m_IN.pkiprintf( " )\n" );
	}

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<< Descriptor Statistics <<<<\n\n" );
}




// This was the old function for fixed Agnesi p = 2, q = 4

//static double agnesi_r0_from_rmin_and_N( double rmin, int nbas ) {
//
//	if (nbas < 6)
//		return (rmin - 0.054) / 0.842; // Fitted for N=4
//	else if (nbas < 8)
//		return (rmin - 0.031) / 0.673; // Fitted for N=6
//	else if (nbas < 10)
//		return (rmin - 0.015) / 0.582; // Fitted for N=8
//	else
//		return (rmin - 0.012) / 0.519; // Fitted for N=10
//}




CPKLAMatrixD CPKModel_XFlare::PrepareAgnesiR0Matrix(
		const CPKLAMatrixD *p_manual_rmin,
		const CPKLAMatrixD *p_manual_r0,
		const CPKLAMatrixD & cutoffs,
		const std::vector<int> & nbas_rad,
		double agnesi_p,
		double agnesi_q,
		CutoffType cutoff_function,
		const std::vector<double> & cutoff_hyps
) {

	const int n_species = GetSystem()->m_iNSpecies;

	m_IN.pkiprintf( PK_COL_WHITE, "\n>>>> Agnesi Transformation Setup of Kernel %d >>>>\n\n", KernelCount() );


	m_IN.pkiprintf( "    ID |  Label |  Count |  Ord | Cov. Radius\n" );
	m_IN.pkiprintf( "  -----|--------|--------|------|------------\n" );

	for (int z=0;z<n_species;z++) {
		const int Z = GetSystem()->m_iaTypeOrd[ z ];
		if (Z < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::PrepareAgnesiR0Matrix(): Error: The Agnesi radial basis needs the element of atom type \"%s\", which is not an element symbol.\n\n",
				GetSystem()->m_saTypes[ z ].c_str() );
			PKABORT;
		}
		const double cov = cordero_covalent_radius( Z );
		m_IN.pkiprintf(
			"    %2d | %6s | %6d | %4d | %11.3f\n",
			z+1,
			GetSystem()->m_saTypes[ z ].c_str(),
			GetSystem()->m_iaTypeCount[ z ],
			Z,
			cov
		);
	}


	m_IN.pkiprintf( "\n  Agnesi parameters:  p = %.6f,  q = %.6f,  a = %.6f\n",
		agnesi_p, agnesi_q, agnesi_a_coeff( agnesi_p,  agnesi_q ) );


	CPKLAMatrixD r0_mat = agnesi_r0_matrix(
		m_IN,
		p_manual_rmin,
		p_manual_r0,
		GetSystem()->m_saTypes,
		GetSystem()->m_iaTypeOrd,
		cutoffs,
		nbas_rad,
		(CPKSnapshot_XFlare*)m_pPreviewSnapshot,
		agnesi_p,
		agnesi_q,
		cutoff_function,
		cutoff_hyps,
		true /*print*/
	);


	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<< Agnesi Transformation Setup of Kernel %d <<<<\n\n", KernelCount() );

	return r0_mat;
}




void agnesi_print_matrix( CPKInstance & inst, const CPKLAMatrixD & mat, const std::vector<std::string> & labels ) {

	inst.pkiprintf( "    %-4s", "" );
	for (int zc=0;zc<(int)labels.size();zc++)
		inst.pkiprintf( "%8s", labels[ zc ].c_str() );
	inst.pkiprintf( "\n" );

	for (int zr=0;zr<(int)labels.size();zr++) {
		inst.pkiprintf( "    %-4s", labels[ zr ].c_str() );
		for (int zc=0;zc<(int)labels.size();zc++)
			inst.pkiprintf( "%8.3f", mat( zr, zc ) );
		inst.pkiprintf( "\n" );
	}
}




CPKLAMatrixD agnesi_r0_matrix(
	CPKInstance & inst,
	const CPKLAMatrixD *p_manual_rmin,
	const CPKLAMatrixD *p_manual_r0,
	const std::vector<std::string> & labels,
	const std::vector<int> & ordinals,
	const CPKLAMatrixD & cutoffs,
	const std::vector<int> & nbas_rad,
	CPKSnapshot_XFlare *previewsnap,
	double agnesi_p,
	double agnesi_q,
	CutoffType cutoff_function,
	const std::vector<double> & cutoff_hyps,
	bool print
) {

	const int n_species = (int)ordinals.size();


	// First step: Create matrix of closest expected distances for element pairs.
	// We use the sum of covalent radii. An exception is H-H, where we take 1.5 instead
	// (not considering H-H bonds here). And for C-C, we pick 1.2 to account for triple bonds.
	// O-O, C-O and C-N are set as well.
	// Then, we divide these values by 1.1 to account for thermal oscillations.

	// It is not critical if a pair of atoms goes below that distance. It is just in a region
	// of slightly lower spatial basis resolution then.

	constexpr double distance_downscale = 1.0 / 1.1;

	CPKLAMatrixD closest_mat = CPKLAMatrixD( inst, n_species, n_species );

	for (int zr=0;zr<n_species;zr++) {
		const int Z1 = ordinals[ zr ];
		for (int zc=0;zc<n_species;zc++) {
			const int Z2 = ordinals[ zc ];
			double closest_dist;
			if ((Z1 == 1) && (Z2 == 1)) // H-H
				closest_dist = 1.5;
			else if ((Z1 == 6) && (Z2 == 6)) // C-C
				closest_dist = 1.2;
			else if ((Z1 == 8) && (Z2 == 8)) // O-O
				closest_dist = 1.5;
			else if (((Z1 == 6) && (Z2 == 8)) || ((Z1 == 8) && (Z2 == 6))) // C-O
				closest_dist = 1.25;
			else if (((Z1 == 6) && (Z2 == 7)) || ((Z1 == 7) && (Z2 == 6))) // C-N
				closest_dist = 1.15;
			else
				closest_dist = cordero_covalent_radius( Z1 ) + cordero_covalent_radius( Z2 );
			closest_mat( zr, zc ) = closest_dist;
		}
	}


	if (print) {

		inst.pkiprintf( "\n" );
		inst.pkiprintf( "  Raw pair covalent distance matrix (literature values):\n" );
		inst.pkiprintf( "  (rows: central atom type, columns: neighbor atom type):\n\n" );

		agnesi_print_matrix( inst, closest_mat, labels );
	}


	if ((previewsnap != NULL) && (previewsnap->m_faaClosestSpeciesDistance.size() != 0)) {

		// Lowest adapted bond length relative to the tabulated one: overlapping atoms or close contacts
		// in the first frame must not disturb the r0 value
		constexpr double bondlen_floor = 0.8;

		inst.pkiprintf( "\n  Adapting bond lengths to first frame...\n" );
		for (int zr=0;zr<n_species;zr++) {
			for (int zc=zr;zc<n_species;zc++) {
				const double dist = previewsnap->m_faaClosestSpeciesDistance[ zr ][ zc ];
				if ((dist > 0.0) && (dist < closest_mat( zr, zc ))) {
					const double minlen = bondlen_floor * closest_mat( zr, zc );
					double newlen = dist;
					if (dist < minlen) {
						inst.pkiprintf_warn( "    Warning: The closest %s - %s distance %.3f in the preview snapshot is below %.1f times the tabulated value, using %.3f.\n",
							labels[ zr ].c_str(), labels[ zc ].c_str(), dist, bondlen_floor, minlen );
						newlen = minlen;
					}
					inst.pkiprintf( "    %2s - %-2s closest distance was reduced to %.3f based on preview snapshot\n",
						labels[ zr ].c_str(), labels[ zc ].c_str(), newlen );
					closest_mat( zr, zc ) = newlen;
					closest_mat( zc, zr ) = newlen;
				}
			}
		}
	}


	// Apply the distance downscaling factor
	for (int zr=0;zr<n_species;zr++)
		for (int zc=0;zc<n_species;zc++)
			closest_mat( zr, zc ) *= distance_downscale;


	if (print) {

		inst.pkiprintf( "\n" );
		inst.pkiprintf( "  Closest expected distance matrix (after downscaling with factor %.4f):\n", distance_downscale );
		inst.pkiprintf( "  (rows: central atom type, columns: neighbor atom type):\n\n" );

		agnesi_print_matrix( inst, closest_mat, labels );
	}


	// User override for minimal distance matrix

	if ((p_manual_rmin != NULL) && (p_manual_rmin->MaxEntry() > 0.0)) {

		// Only elements > 0 in the supplied matrix will override the default entries
		int ti = 0;
		for (int zr=0;zr<n_species;zr++) {
			for (int zc=0;zc<n_species;zc++) {
				if ((*p_manual_rmin)( zr, zc ) > 0) {
					closest_mat( zr, zc ) = (*p_manual_rmin)( zr, zc );
					ti++;
				}
			}
		}

		if (print) {
			inst.pkiprintf( "\n" );
			inst.pkiprintf( "  Manual override of %d distance matrix elements. Result:\n", ti );
			inst.pkiprintf( "  (rows: central atom type, columns: neighbor atom type):\n\n" );

			agnesi_print_matrix( inst, closest_mat, labels );
		}
	}


	// Now, we construct the Agnesi r0 matrix. We chose r0 for each direction (central, neighbor) so
	// that the smallest expected distance still resides in the high-resolution regime. This depends
	// on the number of radial basis functions used.

	CPKLAMatrixD r0_mat( inst, n_species, n_species );

	for (int zr=0;zr<n_species;zr++) {

		for (int zc=0;zc<n_species;zc++) {

			// Rows are central, columns neighbor species: cutoffs( c, n ) goes with nbas_rad[ n ].
			// A direction switched off by a tiny cutoff gets a tiny r0, which is never used.

			//double r0 = agnesi_r0_from_rmin_and_N(
			//	closest_mat( zr, zc ),
			//	nbas_rad[ zc ]
			//);
			//
			//if (r0 > 0.5 * cutoffs( zr, zc ))
			//	r0 = 0.5 * cutoffs( zr, zc ); // Never larger than 0.5 * cutoff
			

			// The last four parameters are internal to the "auto r0" algorithm

			const double r0 = compute_agnesi_auto_r0(
				inst,
				closest_mat( zr, zc ),  // r_min
				cutoffs( zr, zc ),      // r_cut
				nbas_rad[ zc ],         // N
				agnesi_p,               // agnesi_p
				agnesi_q,               // agnesi_q
				cutoff_function,        // cutoff_type
				cutoff_hyps,            // cutoff_hyps
				1.5,                    // beta = 1.50
				0.15,                   // rho_max = 0.15
				0.3,                    // f_min = 0.30
				true                    // use_force_basis = true
			);

			r0_mat( zr, zc ) = r0;
		}
	}


	if (print) {

		inst.pkiprintf( "\n" );
		inst.pkiprintf( "  Agnesi r0 matrix:\n" );
		inst.pkiprintf( "  (rows: central atom type, columns: neighbor atom type):\n\n" );

		agnesi_print_matrix( inst, r0_mat, labels );
	}


	// User override for r0 matrix

	if ((p_manual_r0 != NULL) && (p_manual_r0->MaxEntry() > 0.0)) {

		// Only elements > 0 in the supplied matrix will override the default entries
		int ti = 0;
		for (int zr=0;zr<n_species;zr++) {
			for (int zc=0;zc<n_species;zc++) {
				if ((*p_manual_r0)( zr, zc ) > 0) {
					r0_mat( zr, zc ) = (*p_manual_r0)( zr, zc );
					ti++;
				}
			}
		}

		if (print) {
			inst.pkiprintf( "\n" );
			inst.pkiprintf( "  Manual override of %d r0 matrix elements. Result:\n", ti );
			inst.pkiprintf( "  (rows: central atom type, columns: neighbor atom type):\n\n" );

			agnesi_print_matrix( inst, r0_mat, labels );
		}
	}


	return r0_mat;
}




// Covalent radii in Angstrom from Cordero et al., Dalton Trans. 2008, 2832–2838
// Convention as in ASE/MACE: C (sp3 = 0.76), Mn/Fe/Co (low-spin).
double cordero_covalent_radius( int Z ) {
	static constexpr std::array<double, 97> cRadii = {
		0.00,                                                       //  0: Dummy
		0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, //  1–10: H  – Ne
		1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, // 11–20: Na – Ca
		1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, // 21–30: Sc – Zn
		1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, // 31–40: Ga – Zr
		1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, // 41–50: Nb – Sn
		1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, // 51–60: Sb – Nd
		1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, // 61–70: Pm – Yb
		1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, // 71–80: Lu – Hg
		1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, // 81–90: Tl – Th
		2.00, 1.96, 1.90, 1.87, 1.80, 1.69                          // 91–96: Pa – Cm
	};

	if ((Z < 1) || (Z >= static_cast<int>(cRadii.size()))) {
		pkprintf_err( "\ncordero_covalent_radius(): Error: No covalent radius for atomic number %d (known for 1 to %d).\n\n",
			Z, (int)cRadii.size() - 1 );
		PKABORT;
	}
	return cRadii[ Z ];
}




#ifdef UNUSED_CODE

int CPKModel_XFlare::Scan_Hyperparameters( CPKSnapshot_XFlare *snap ) {

	int z, z2;


	m_IN.pkiprintf( PK_COL_WHITE, "\n>>>>>> Hyperparameter Scan >>>>>>\n\n" );

	m_IN.pkiprintf( "Current values:\n" );
	for (z=0;z<(int)m_pImpl->m_pSGPModel->m_hyperparameters.size();z++)
		m_IN.pkiprintf( "%3d:  %f\n", z+1, m_pImpl->m_pSGPModel->m_hyperparameters[ z ] );

	m_pImpl->m_pSGPModel->compute_likelihood_stable();

	m_IN.pkiprintf( "\nLog likelihood: %f\n", m_pImpl->m_pSGPModel->m_log_marginal_likelihood );

	m_pImpl->m_pSGPModel->compute_likelihood_gradient_stable();

	m_IN.pkiprintf( "Log likelihood: %f\n", m_pImpl->m_pSGPModel->m_log_marginal_likelihood );

	m_IN.pkiprintf( "\n" );

	m_IN.pkiprintf( "Gradient:\n" );
	for (z=0;z<(int)m_pImpl->m_pSGPModel->m_hyperparameters.size();z++)
		m_IN.pkiprintf( "%3d:  %f\n", z+1, m_pImpl->m_pSGPModel->m_likelihood_gradient( z ) );

	std::vector<double> local_hyps = m_pImpl->m_pSGPModel->m_hyperparameters;


	/*************************************************************/

	//local_hyps[ 0 ] = 2.7;
	//local_hyps[ 1 ] = 220.0;
	//local_hyps[ 2 ] = 0.17;

	m_IN.pkiprintf( "-------------------------------------------------------------------------\n" );

	const int steps = 50;
	const double fn_min = 0.1;
	const double fn_max = 10.0;
	double factor = pow( fn_max / fn_min, 1.0 / (steps-1) );
	double fn = fn_min;
	double mae = 0.0, rmse = 0.0, max = 0.0;

	m_pImpl->m_pSGPModel->precompute_KnK();

	for (z=0;z<steps;z++) {

		//local_hyps[ 2 ] = fn * m_fUnitFactor;
		//local_hyps[ 2 ] = fn;
		local_hyps[ 0 ] = fn;

		SetHyperparameters( local_hyps );

		//m_IN.pkiprintf( "\nNew values:\n" );
		//for (z=0;z<(int)m_pSGPModel->hyperparameters.size();z++)
		//	m_IN.pkiprintf( "%3d:  %f\n", z+1, m_pSGPModel->hyperparameters[ z ] );

		//m_IN.pkiprintf( "A\n" );

		if (snap != NULL) {

			m_pImpl->m_pSGPModel->predict_mean( *(CXF_Structure*)snap->m_pStructure );

			snap->m_vaPredictedForces.resize( GetSystem()->GetAtomCount() );

			for (z2=0;z2<GetSystem()->GetAtomCount();z2++) {
				snap->m_vaPredictedForces[ z2 ][ 0 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+1 ) / m_fUnitFactor;
				snap->m_vaPredictedForces[ z2 ][ 1 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+2 ) / m_fUnitFactor;
				snap->m_vaPredictedForces[ z2 ][ 2 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+3 ) / m_fUnitFactor;
			}

			//m_IN.pkiprintf( "B\n" );

			snap->CalcForceDeviation( mae, rmse, max );
		}

		//m_IN.pkiprintf( "C\n" );

		//m_pSGPModel->compute_likelihood_stable();
		m_pImpl->m_pSGPModel->compute_likelihood_gradient_stable();

	/*	m_IN.pkiprintf( "\nLog likelihood: %f\n", m_pSGPModel->log_marginal_likelihood );

		m_IN.pkiprintf( "\n" );

		m_IN.pkiprintf( "Gradient:\n" );
		for (z=0;z<(int)m_pSGPModel->hyperparameters.size();z++)
			m_IN.pkiprintf( "%3d:  %f\n", z+1, m_pSGPModel->likelihood_gradient( z ) );*/

		m_IN.pkiprintf( "%10.6f  %20.6f  %20.6f", fn, m_pImpl->m_pSGPModel->m_log_marginal_likelihood,
			m_pImpl->m_pSGPModel->m_likelihood_gradient( 0 ) );

		if (snap != NULL)
			m_IN.pkiprintf( "  %9.3f  %9.3f  %9.3f", mae, rmse, max );

		m_IN.pkiprintf( "\n" );

		fn *= factor;
	}

	// Free the KnK cache, the add/remove functions would keep updating it for nothing
	// The Cholesky_M solver keeps it up to date and uses it
	if (m_iSolverMethod != XFLARE_SOLVER_CHOLESKY_M)
		m_pImpl->m_pSGPModel->KnK_cache_clear();

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<<<< Hyperparameter Scan <<<<<<\n\n\n" );

	return PK_SUCCESS;
}

#endif // UNUSED_CODE





/**************************************************************************************
****                                        *******************************************
****    CPKSnapshot_XFlare implementation   *******************************************
****                                        *******************************************
**************************************************************************************/




#ifdef UNUSED_CODE

int CPKSnapshot_XFlare::WritePDB_LocalUncertainty( const char *s ) const {

	// Based on the file format description found on
	// ftp://ftp.wwpdb.org/pub/pdb/doc/format_descriptions/Format_v33_A4.pdf

	int z;
	time_t now;
	struct tm *tm_now;
	const char *month;
	char elStr[ 5 ];
	FILE *f;


	//f = fopen( s, "a+b" );
	f = OpenFileWrite( s );

	if (f == NULL) {
		m_IN.pkiprintf_err( "\nCPKSnapshot_XFlare::WritePDB_LocalUncertainty(): Error: Could not open \"%s\" for writing.\n\n", s );
		return PK_ERR_ACCESS_DENIED;
	}

	now = time( NULL );
	tm_now = localtime( &now );

	switch( tm_now->tm_mon ) {
		case  0: month = "JAN"; break;
		case  1: month = "FEB"; break;
		case  2: month = "MAR"; break;
		case  3: month = "APR"; break;
		case  4: month = "MAY"; break;
		case  5: month = "JUN"; break;
		case  6: month = "JUL"; break;
		case  7: month = "AUG"; break;
		case  8: month = "SEP"; break;
		case  9: month = "OCT"; break;
		case 10: month = "NOV"; break;
		case 11: month = "DEC"; break;
		default: month = "???";
	}

	fprintf(
		f,
		"HEADER    %-40s%02d-%3s-%02d   1ORC\n",
		"Prokyon ML Trajectory Frame",
		tm_now->tm_mday,
		month,
		(tm_now->tm_year+1900)%100
	);

	fprintf( f, "TITLE     (no comment)\n" );

	fprintf( f, "COMPND    UNNAMED\n" );

	fprintf( f, "AUTHOR    GENERATED BY Prokyon\n" );

	for (z=0;z<m_SYS.GetAtomCount();z++) {

		sprintf( elStr, "%2s", m_SYS.m_saLabels[ z ].c_str() );

		double tf;

		if (m_faLoc.size() != 0)
			tf = m_faLoc[ z ] * 50.0; // To fill the "%6.2f" format...
		else
			tf = 0;

		fprintf(
			f,
			"HETATM%5d %3s  LIG  %4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s  \n",
			z+1,
			m_SYS.m_saLabels[ z ].c_str(),
			1,
			m_vaPositions[ z ][ 0 ],
			m_vaPositions[ z ][ 1 ],
			m_vaPositions[ z ][ 2 ],
			0.0,
			tf,
			elStr
		);
	}

	fprintf( f, "END\n" );

	fclose( f );

	return PK_SUCCESS;
}

#endif // UNUSED_CODE




void CPKSnapshot_XFlare::FreeData() {

	if (m_pStructure != NULL) {
		delete (CXF_Structure*)m_pStructure;
		m_pStructure = NULL;
	}
}




int CPKSnapshot_XFlare::GetDescriptorCount( int kernel ) const {

	return ((CXF_Structure*)m_pStructure)->m_descriptors[ kernel ].m_n_descriptors;
}





#endif



