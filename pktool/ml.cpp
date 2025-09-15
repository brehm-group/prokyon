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



#ifdef PK_BUILD_PKTOOL



const char *GetRevisionInfo_ml( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_ml() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "ml.h"
#include "../pk_timing.h"

#include "../flare/descriptors/b2.h"
#include "../flare/kernels/normalized_dot_product.h"
#include "../flare/bffs/sparse_gp.h"

#include <random>






bool CSnapshot::ReadXYZ( FILE *f, bool force ) {

	char buf[1024], *p, *q;
	int n, z, z2, nc;
	bool needlabels;

	
	if (f == NULL) {
		pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: File handle is NULL.\n\n" );
		return false;
	}

	fgets( buf, 1023, f );

	if (feof(f))
		return false;

	n = atoi( buf );

	fgets( buf, 1023, f );

	if (!force)
		m_sComment = (const char*)buf;

	if (m_pSystem->m_iNOA == 0) {
		m_pSystem->m_iNOA = n;
		m_pSystem->m_saLabels.resize( n );
		needlabels = true;
	} else {
		if (m_pSystem->m_iNOA != n) {
			pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected atom count %d != %d.\n\n", n, m_pSystem->m_iNOA );
			return false;
		}
		needlabels = false;
	}

	m_vaPositions.resize( n );
	m_vaDFTForces.resize( n );

	nc = 0;

	for (z=0;z<n;z++) {
		fgets( buf, 1023, f );
		if (feof( f )) {
			pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected end of file at coordinate line %d/%d.\n\n", z+1, n );
			return false;
		}
		p = buf;
		for (z2=0;z2<7;z2++) {
			while ((*p == ' ') || (*p == '\t'))
				p++;
			q = p;
			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
				q++;
			if ((*q == 0) || (q == p)) {
				if (z != 0) {
					if (nc != z2) {
						pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected number of columns (%d != %d) in line %d.\n\n", z2, nc, z+1 );
						return false;
					}
				} else {
					nc = z2;
					if ((nc != 4) && (nc != 7)) {
						pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected number of columns %d.\n\n", nc );
						return false;
					}
				}
				break;
			}
			*q = 0;
			switch(z2) {
				case 0:
					if (needlabels)
						m_pSystem->m_saLabels[z] = (const char*)p;
					else if (strcmp( p, m_pSystem->m_saLabels[z].c_str() ) != 0) {
						pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected label at position %d/%d: \"%s\" != \"%s\".\n\n",
							z+1, n, p, m_pSystem->m_saLabels[z].c_str() );
						return false;
					}
					break;
				case 1:
					if (force)
						m_vaDFTForces[z][0] = atof( p );
					else
						m_vaPositions[z][0] = atof( p );
					break;
				case 2:
					if (force)
						m_vaDFTForces[z][1] = atof( p );
					else
						m_vaPositions[z][1] = atof( p );
					break;
				case 3:
					if (force)
						m_vaDFTForces[z][2] = atof( p );
					else
						m_vaPositions[z][2] = atof( p );
					break;
				case 4:
					m_vaDFTForces[z][0] = atof( p );
					break;
				case 5:
					m_vaDFTForces[z][1] = atof( p );
					break;
				case 6:
					m_vaDFTForces[z][2] = atof( p );
					break;
			}
			p = q+1;
		}
	}

	return true;
}



void CSnapshot::CalcForceDeviation( double & mae, double & rmse, double & max ) {

	int z;
	double tf;

	mae = 0;
	rmse = 0;
	max = 0;

	for (z=0;z<m_pSystem->m_iNOA*3;z++) {
		tf = m_vaMLForces[z/3][z%3] - m_vaDFTForces[z/3][z%3];
		mae += fabs( tf );
		rmse += tf * tf;
		if (fabs(tf) > max)
			max = fabs(tf);
	}

	mae /= (double)(m_pSystem->m_iNOA*3);
	rmse = sqrt( rmse / (double)(m_pSystem->m_iNOA*3) );
}



void CSnapshot::FreeData() {

	if (m_pStructure != NULL) {
		delete (Structure*)m_pStructure;
		m_pStructure = NULL;
	}
}



bool SkipXYZ( FILE *f ) {

	char buf[1024];
	int n, z;

	
	if (f == NULL) {
		pkprintf_err( "\nCSnapshot::SkipXYZ(): Error: File handle is NULL.\n\n" );
		return false;
	}

	fgets( buf, 1023, f );

	if (feof(f))
		return false;

	n = atoi( buf );

	fgets( buf, 1023, f );

	for (z=0;z<n;z++) {
		fgets( buf, 1023, f );
		if (feof( f )) {
			pkprintf_err( "\nCSnapshot::SkipXYZ(): Error: Unexpected end of file at coordinate line %d/%d.\n\n", z+1, n );
			return false;
		}
	}

	return true;
}



void CSystem::BuildTypes( bool element ) {

	int z, z2;
	char buf[128], *p;

	m_saTypes.clear();
	m_iaTypeCount.clear();
	m_iaType.resize( m_iNOA );

	for (z=0;z<(int)m_saLabels.size();z++) {

		strcpy( buf, m_saLabels[z].c_str() );

		if (element) {
			p = strchr( buf, '_' );
			if (p != NULL)
				*p = 0;
		}

		for (z2=0;z2<(int)m_saTypes.size();z2++) {
			if (strcmp( buf, m_saTypes[z2].c_str() ) == 0) {
				m_iaType[z] = z2;
				m_iaTypeCount[z2]++;
				goto _found;
			}
		}

		m_iaType[z] = (int)m_saTypes.size();
		m_saTypes.push_back( (const char*)buf );
		m_iaTypeCount.push_back( 1 );

_found:;
	}

	m_iNSpecies = (int)m_saTypes.size();
}



void CSystem::PrintTypeInfo() const {

	int z;

	pkprintf( "System contains %d types:\n", (int)m_saTypes.size() );
	for (z=0;z<(int)m_saTypes.size();z++)
		pkprintf( "    Type %2d:  %-8s  (%5d atoms)\n", z+1, m_saTypes[z].c_str(), m_iaTypeCount[z] );
	pkprintf( "\n" );
}



void CSystem::ReadTrajectory( const char *pos, const char *frc, const bool energies, const int start, const int steps, const int stride ) {

	UNUSED(start);

	FILE *fp=NULL, *ff=NULL;
	char buf[256], *p, *q;
	CSnapshot *snap;
	std::string comment;
	int n, z, z2;
	double tf, tf2;


	pkprintf( "\n>>> Reading Trajectory >>>\n\n" );

	pkprintf( "ReadTrajectory(): Reading trajectory file \"%s\"...\n", pos );

	fp = fopen( pos, "rb" );
	
	if (fp == NULL) {
		pkprintf_err( "ReadTrajectory(): Error: Could not open position trajectory \"%s\" for reading.\n\n", pos );
		return;
	}
	
	if (frc != NULL) {

		ff = fopen( frc, "rb" );

		if (ff == NULL) {
			pkprintf_err( "ReadTrajectory(): Error: Could not open force trajectory \"%s\" for reading.\n\n", frc );
			return;
		}
	}
	
	n = 0;
	
	while (!feof(fp)) {
	
		snap = new CSnapshot( this );
	
		if (!snap->ReadXYZ( fp )) {
			delete snap;
			break;
		}
	
		if (frc != NULL) {
			if (!snap->ReadXYZ( ff, true )) {
				pkprintf_err( "ReadTrajectory(): Error: Could not read from force trajectory.\n\n" );
				return;
			}
		}
	
		for (z=0;z<(int)snap->m_vaDFTForces.size();z++)
			snap->m_vaDFTForces[z] *= m_fForceUnit;
	
		if (energies) {
			strcpy( buf, snap->m_sComment.c_str() );
			p = strstr( buf, "E =" );
			if (p != NULL) {
				p += 3;
				while ((*p == ' ') || (*p == '\t'))
					p++;
				q = p;
				while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
					q++;
				*q = 0;
				if (IsValidFloat( p )) {
					if (m_fDFTEnergyOffset == 0) {
						m_fDFTEnergyOffset = atof( p ) * ENER_HARTREE2KJMOL + 70.0*m_iNOA;
						//pkprintf( "@ Set DFT energy offset to %f\n", m_fDFTEnergyOffset );
						snap->m_fDFTEnergy = -70.0*m_iNOA;
					} else
						snap->m_fDFTEnergy = (atof( p ) * ENER_HARTREE2KJMOL) - m_fDFTEnergyOffset;
					snap->m_bHaveEnergy = true;
				} else
					pkprintf_err( PK_COL_PINK, "\nWarning: Energy \"%s\" is not a valid float.\n\n", p );
			} else
				pkprintf_err( PK_COL_PINK, "\nWarning: Energy not found im comment line.\n\n" );
		}
	
		m_oaSnapshots.push_back( snap );
	
		n++;
	
		if (stride > 1) {
			for (z=0;z<stride-1;z++) {
				if (!SkipXYZ( fp )) {
					pkprintf_err( "ReadTrajectory(): Error: Could not skip in position trajectory.\n\n" );
					return;
				}
				if (frc != NULL) {
					if (!SkipXYZ( ff )) {
						pkprintf_err( "ReadTrajectory(): Error: Could not skip in force trajectory.\n\n" );
						return;
					}
				}
				n++;
			}
		}
	
		if ((steps > 0) && (n >= steps))
			break;
	}
	
	fclose( fp );
	if (frc != NULL)
		fclose( ff );

	pkprintf( "ReadTrajectory(): Done. Read %lu snapshots.\n", (unsigned long)m_oaSnapshots.size() );
	
	tf = 0;
	tf2 = 0;
	for (z=0;z<(int)m_oaSnapshots.size();z++) {
		for (z2=0;z2<m_iNOA;z2++) {
			if (m_oaSnapshots[z]->m_vaDFTForces[z2].GetLength() > tf)
				tf = m_oaSnapshots[z]->m_vaDFTForces[z2].GetLength();
			tf2 += m_oaSnapshots[z]->m_vaDFTForces[z2].GetLengthSqr();
		}
	}
	
	pkprintf( "\nRMS force is %.5f kJ mol^-1 Angstrom^-1, maximum is %.5f\n",
		sqrt( tf2 / ((double)m_oaSnapshots.size()*m_iNOA) ),
		tf
	);
	
	pkprintf( "\nBuilding types...\n" );
	
	BuildTypes( true );
	
	PrintTypeInfo();
	
	pkprintf( "\n<<< Reading Trajectory Done <<<\n\n" );
}



void CSystem::ShuffleFrames( unsigned long seed ) {
  
	if (seed != 0) {
		std::mt19937 generator( seed );
		std::shuffle( m_oaSnapshots.begin(), m_oaSnapshots.end(), generator );
	} else {
		std::mt19937 generator( 123 );
		std::shuffle( m_oaSnapshots.begin(), m_oaSnapshots.end(), generator );
	}
}



void CSystem::SetCell_Cubic( double f ) {

	m_mCell.Resize( 3, 3 );

	m_mCell(0,0) = f;
	m_mCell(0,1) = 0.0;
	m_mCell(0,2) = 0.0;

	m_mCell(1,0) = 0.0;
	m_mCell(1,1) = f;
	m_mCell(1,2) = 0.0;

	m_mCell(2,0) = 0.0;
	m_mCell(2,1) = 0.0;
	m_mCell(2,2) = f;
}



CSystem::~CSystem() {

	for (int i=0;i<(int)m_oaSnapshots.size();i++)
		delete m_oaSnapshots[i];
}



void CMLModel::AddDescriptor_B2( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new B2(
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );
}



void CMLModel::AddDescriptor_B2_Custom( double cutoff, int n_rad, int l_max, std::string custom_cut, std::vector<double> custom_cut_hyps, std::string custom_rad, std::vector<double> custom_rad_hyps ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	if (custom_cut.length() != 0) {
		cutoff_hyps = custom_cut_hyps;
	} else {
		custom_cut = "quadratic";
	}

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

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new B2(
		custom_rad, // Radial basis set
		custom_cut, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );
}



void CMLModel::Initialize() {

	int z;

	for (z=0;z<(int)m_oaDescriptors.size();z++)
		m_oaKernels.push_back( new NormalizedDotProduct( m_fKernelSigma, m_iKernelPower ) );

	m_pSGPModel = new SparseGP(
		m_oaKernels,
		m_fNoiseEnergy,
		m_fNoiseForce,
		m_fNoiseStress
	);
}



CMLModel::~CMLModel() {

	int i;

	for (i=0;i<(int)m_oaKernels.size();i++)
		delete m_oaKernels[i];

	if (m_pSGPModel != NULL)
		delete m_pSGPModel;

	for (i=0;i<(int)m_oaTrainingStructures.size();i++)
		delete m_oaTrainingStructures[i].second;
  
	for (i=0;i<(int)m_oaDescriptors.size();i++)
		delete m_oaDescriptors[i];
  
	//if (m_pCurrentStruct != NULL)
	//	delete m_pCurrentStruct;
}



void CMLModel::AddTrainingStructure( CSnapshot *snap, const int nenvs, const double threshold ) {

	PK_TIMER_START_1( FLARE_ML_AddTrainingStructure );

	CPKMatrixD positions;
	Structure *str;
	int z;

	//double t0, t1, t2, t3;

	//t0 = PKGetTime();


	positions.Resize( m_pSystem->m_iNOA, 3 );

	for (z=0;z<m_pSystem->m_iNOA;z++) {
		positions(z,0) = snap->m_vaPositions[z][0];
		positions(z,1) = snap->m_vaPositions[z][1];
		positions(z,2) = snap->m_vaPositions[z][2];
	}

	if (snap->m_pStructure == NULL) {

		str = new Structure(
			m_pSystem->m_mCell,
			m_pSystem->m_iaType,
			positions,
			m_fMaxCutoff,
			m_oaDescriptors
		);

		snap->m_pStructure = (void*)str;

	} else
		str = (Structure*)snap->m_pStructure;

	str->forces.Resize( 3*m_pSystem->m_iNOA );

	for (z=0;z<3*m_pSystem->m_iNOA;z++)
		str->forces(z) = snap->m_vaDFTForces[z/3][z%3];

	if (snap->m_bHaveEnergy) {
		str->energy.Resize( 1 );
		str->energy( 0 ) = snap->m_fDFTEnergy;
	}

	m_oaTrainingStructures.push_back( std::pair<CSnapshot*,Structure*> ( snap, str ) );

	m_pSGPModel->add_training_structure( *str );

	if ((nenvs == 0) && (threshold < 1.0e-12)) {
		m_pSGPModel->add_all_environments( *str );
	} else {
		std::vector<int> n_added( m_pSGPModel->n_kernels, nenvs );
		m_pSGPModel->add_uncertain_environments( *str, n_added, threshold );
	}

	PK_TIMER_STOP_1( FLARE_ML_AddTrainingStructure );
}



void CMLModel::PredictStructure( CSnapshot *snap, bool mean, bool local, bool sor, bool dtc ) {

	PK_TIMER_START_1( FLARE_ML_PredictStructure );

	CPKMatrixD positions;
	int z;
	//double t0;


	//m_pCurrentSnapshot = snap;

	positions.Resize( m_pSystem->m_iNOA, 3 );

	for (z=0;z<m_pSystem->m_iNOA;z++) {
		positions(z,0) = snap->m_vaPositions[z][0];
		positions(z,1) = snap->m_vaPositions[z][1];
		positions(z,2) = snap->m_vaPositions[z][2];
	}

	//if (m_pCurrentStruct != NULL)
	//	delete m_pCurrentStruct;

	Structure *str;

	if (snap->m_pStructure == NULL) {

		str = new Structure(
			m_pSystem->m_mCell,
			m_pSystem->m_iaType,
			positions,
			m_fMaxCutoff,
			m_oaDescriptors
		);

		snap->m_pStructure = (void*)str;

	} else
		str = (Structure*)snap->m_pStructure;

/*	m_pCurrentStruct = new Structure(
		m_pSystem->m_mCell,
		m_pSystem->m_iaType,
		positions,
		m_fMaxCutoff,
		m_oaDescriptors
	);*/

	//t0 = PKGetTime();

	m_pSGPModel->predict_multiple( *str, mean, local, sor );

	//m_pCurrentSnapshot->m_fTimePredictMean = PKGetTime() - t0;

	if (mean) {

		snap->m_vaMLForces.resize( m_pSystem->m_iNOA );

		snap->m_fMLEnergy = str->mean_efs(0);

		for (z=0;z<m_pSystem->m_iNOA;z++) {
			snap->m_vaMLForces[z][0] = str->mean_efs(z*3+1);
			snap->m_vaMLForces[z][1] = str->mean_efs(z*3+2);
			snap->m_vaMLForces[z][2] = str->mean_efs(z*3+3);
		}
	}


	if (local) {

		snap->m_faLoc.resize( m_pSystem->m_iNOA );

		// These seem to exist only once per atom (not per Cartesian direction), and it starts at index 0 (no total energy)...
		for (z=0;z<m_pSystem->m_iNOA;z++)
			snap->m_faLoc[z] = str->local_uncertainties[0](z);
	}


	if (sor) {

		snap->m_faSOR.resize( m_pSystem->m_iNOA );

		for (z=0;z<m_pSystem->m_iNOA;z++)
			snap->m_faSOR[z] = sqrt( SQR(str->variance_efs(z*3+1)) + SQR(str->variance_efs(z*3+2)) + SQR(str->variance_efs(z*3+3)) );
	}


	if (dtc) {

		#ifndef PK_FLARE_LOWMEM

			snap->m_faDTC.resize( m_pSystem->m_iNOA );

			m_pSGPModel->predict_DTC( *str );  // "Deterministic Training Conditional"

			for (z=0;z<m_pSystem->m_iNOA;z++)
				snap->m_faDTC[z] = sqrt( SQR(str->variance_efs(z*3+1)) + SQR(str->variance_efs(z*3+2)) + SQR(str->variance_efs(z*3+3)) );

		#else // DTC is not yet adapted to LOWMEM...

			for (z=0;z<m_pSystem->m_iNOA;z++)
				snap->m_faDTC[z] = 0;

		#endif
	}


/*		if (unc) {

			//std::vector<double> sor, dtc, loc;
			FILE *a;

			a = fopen( "unc.csv", "wb" );


			t0 = PKGetTime();

			m_pSGPModel->predict_SOR( *m_pCurrentStruct );  // "Subset of Regressors"

			m_pCurrentSnapshot->m_fTimePredictSOR = PKGetTime() - t0;

			for (z=0;z<m_pSystem->m_iNOA;z++)
				m_pCurrentSnapshot->m_faSOR[z] = sqrt( SQR(m_pCurrentStruct->variance_efs(z*3+1)) + SQR(m_pCurrentStruct->variance_efs(z*3+2)) + SQR(m_pCurrentStruct->variance_efs(z*3+3)) );


			t0 = PKGetTime();

			m_pSGPModel->predict_local_uncertainties( *m_pCurrentStruct );  // "Deterministic Training Conditional"

			m_pCurrentSnapshot->m_fTimePredictLoc = PKGetTime() - t0;

			// These seem to exist only once per atom (not per Cartesian direction), and it starts at index 0 (no total energy)...
			for (z=0;z<m_pSystem->m_iNOA;z++)
				m_pCurrentSnapshot->m_faLoc[z] = m_pCurrentStruct->local_uncertainties[0](z);

			fprintf( a, "Atom;DFTFrc;RealErr;SOR;DTC;Loc\n" );

			for (z=0;z<m_pSystem->m_iNOA;z++)
				fprintf( a, "%3d;  %.10f;  %.10f;  %.10f;  %.10f;  %.10f;\n",
					z+1,
					sqrt( SQR(snap->m_vaDFTForces[z][0]) + SQR(snap->m_vaDFTForces[z][1]) + SQR(snap->m_vaDFTForces[z][2]) ),
					sqrt( SQR(snap->m_vaDFTForces[z][0]-snap->m_vaMLForces[z][0]) + SQR(snap->m_vaDFTForces[z][1]-snap->m_vaMLForces[z][1]) + SQR(snap->m_vaDFTForces[z][2]-snap->m_vaMLForces[z][2]) ),
					m_pCurrentSnapshot->m_faSOR[z],
					m_pCurrentSnapshot->m_faDTC[z],
					m_pCurrentSnapshot->m_faLoc[z]
				);

			fclose( a );
		}*/


	PK_TIMER_STOP_1( FLARE_ML_PredictStructure );
}



void CMLModel::UpdateModel() {

	PK_TIMER_START_1( FLARE_ML_UpdateModel );

	m_pSGPModel->update_matrices_QR();

	PK_TIMER_STOP_1( FLARE_ML_UpdateModel );
}



int CMLModel::GetNumEnvironments() const {

	int z, z2, nenv;

	nenv = 0;

	for (z=0;z<(int)m_pSGPModel->sparse_indices.size();z++)
		for (z2=0;z2<(int)m_pSGPModel->sparse_indices[z].size();z2++)
			nenv += (int)m_pSGPModel->sparse_indices[z][z2].size();

	return nenv;
}



void CMLModel::GetNumEnvironmentsBySpecies( std::vector<int> & res ) const {

	int z, z2, z3, idx;

	res.resize( m_pSystem->m_iNSpecies );
	for (z=0;z<m_pSystem->m_iNSpecies;z++)
		res[z] = 0;

	for (z=0;z<(int)m_pSGPModel->sparse_indices.size();z++) {
		for (z2=0;z2<(int)m_pSGPModel->sparse_indices[z].size();z2++) {
			for (z3=0;z3<(int)m_pSGPModel->sparse_indices[z][z2].size();z3++) {
				idx = m_pSGPModel->sparse_indices[z][z2][z3];
				res[ m_pSystem->m_iaType[idx] ]++;
			}
		}
	}
}





#endif




