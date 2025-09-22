

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include "structure.h"
#include <fstream> // File operations
#include <iostream>

#include "debugprint.h"

#include "../pk_tools.h"



Structure::Structure() {
}



Structure::Structure( const CPKMatrix3 & cell, const std::vector<int> & species, const std::vector<CPKVector3> & positions ) {

	m_bPeriodic = true;

	// Set cell, species, and positions.
	this->cell = cell;
	this->species = species;
	this->positions = positions;
	single_sweep_cutoff = get_single_sweep_cutoff();
	volume = fabs( cell.Det() );
	noa = (int)species.size();

/*	cell_transpose = cell.Transpose();
	cell_transpose_inverse = cell_transpose.Inverse();
	cell_dot = PK_MatMatMul( cell, cell_transpose );
	cell_dot_inverse = cell_dot.Inverse();*/

	cell_inverse = cell;
	cell_inverse.Invert();

	// Store wrapped positions.
	this->wrapped_positions = wrap_positions();
}



Structure::Structure(
		const CPKMatrix3 & cell, const std::vector<int> & species, const std::vector<CPKVector3> & positions,
		double cutoff, std::vector<Descriptor*> descriptor_calculators )
		: Structure( cell, species, positions )
	{
	
	PK_TIMER_START_2( FLARE_STRUCT_constructor );

	this->cutoff = cutoff;
	this->descriptor_calculators = descriptor_calculators;
	sweep = (int)ceil(cutoff / single_sweep_cutoff);

	// Initialize neighbor count.
	//neighbor_count = Eigen::VectorXi::Zero(noa);
	//cumulative_neighbor_count = Eigen::VectorXi::Zero(noa + 1);
	neighbor_count = std::vector<int>( noa, 0 );
	cumulative_neighbor_count = std::vector<int>( noa + 1, 0 );

	compute_neighbors();

	compute_descriptors();

	PK_TIMER_STOP_2( FLARE_STRUCT_constructor );
}



Structure::Structure( const std::vector<int> & species, const std::vector<CPKVector3> & positions ) {

	// Non-periodic constructor

	m_bPeriodic = false;

	// Set cell, species, and positions.
	this->species = species;
	this->positions = positions;
	//single_sweep_cutoff = get_single_sweep_cutoff();
	single_sweep_cutoff = 0;
	volume = 0;
	noa = (int)species.size();

	// Store wrapped positions (dummy as non-periodic)
	//this->wrapped_positions = wrap_positions();
	wrapped_positions = positions;
}



Structure::Structure(
		const std::vector<int> & species, const std::vector<CPKVector3> & positions,
		double cutoff, std::vector<Descriptor*> descriptor_calculators )
		: Structure( species, positions )
	{

	PK_TIMER_START_2( FLARE_STRUCT_constructor );

	// Non-periodic constructor

	this->cutoff = cutoff;
	this->descriptor_calculators = descriptor_calculators;
	sweep = 0;

	// Initialize neighbor count.
	//neighbor_count = Eigen::VectorXi::Zero(noa);
	//cumulative_neighbor_count = Eigen::VectorXi::Zero(noa + 1);
	neighbor_count = std::vector<int>( noa, 0 );
	cumulative_neighbor_count = std::vector<int>( noa + 1, 0 );

	compute_neighbors();

	compute_descriptors();

	PK_TIMER_STOP_2( FLARE_STRUCT_constructor );
}



void Structure::compute_descriptors() {

	descriptors.clear();
	for (int i = 0; i < (int)descriptor_calculators.size(); i++)
		descriptors.push_back( descriptor_calculators[i]->compute_struc( *this ) );
}



void Structure::compute_neighbors() {

	PK_TIMER_START_2( FLARE_compute_neighbors );

	if (m_bPeriodic) {

		// Count the neighbors of each atom and compute the relative positions
		// of all candidate neighbors.
		const int sweep_unit = 2 * sweep + 1;
		const int sweep_no = sweep_unit * sweep_unit * sweep_unit;
		CPKMatrixD all_positions = CPKMatrixD::Zero( noa * noa * sweep_no, 4 );

		//Eigen::VectorXi all_indices = Eigen::VectorXi::Zero(noa * noa * sweep_no);
		std::vector<int> all_indices( noa * noa * sweep_no, 0 );

		const double ax = cell( 0, 0 );
		const double ay = cell( 0, 1 );
		const double az = cell( 0, 2 );
		const double bx = cell( 1, 0 );
		const double by = cell( 1, 1 );
		const double bz = cell( 1, 2 );
		const double cx = cell( 2, 0 );
		const double cy = cell( 2, 1 );
		const double cz = cell( 2, 2 );

		const double cutoffsq = cutoff*cutoff;

		// Compute neighbor lists and relative positions.
PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < noa; i++) {

			const CPKVector3 pos_atom = wrapped_positions[i];
			const int i_index = i * noa * sweep_no;
			int counter = 0;

			for (int j = 0; j < noa; j++) {

				//CPKVectorD diff_curr = PK_VecDiff( wrapped_positions.GetRowVector(j), pos_atom );
				const double dx = wrapped_positions[j][0] - pos_atom[0];
				const double dy = wrapped_positions[j][1] - pos_atom[1];
				const double dz = wrapped_positions[j][2] - pos_atom[2];

				for (int s1 = -sweep; s1 < sweep + 1; s1++) {
					for (int s2 = -sweep; s2 < sweep + 1; s2++) {
						for (int s3 = -sweep; s3 < sweep + 1; s3++) {

							//CPKVectorD im = PK_VecAdd( diff_curr, PK_VecScale( s1, cell.GetRowVector(0) ), PK_VecScale( s2, cell.GetRowVector(1) ), PK_VecScale( s3, cell.GetRowVector(2) ) );
							//double dist = sqrt( im(0) * im(0) + im(1) * im(1) + im(2) * im(2) );

							const double imx = dx + s1 * ax + s2 * bx + s3 * cx;
							const double imy = dy + s1 * ay + s2 * by + s3 * cy;
							const double imz = dz + s1 * az + s2 * bz + s3 * cz;

							const double distsq = imx*imx + imy*imy + imz*imz;

							// Store coordinates and distance.
							if ((distsq < cutoffsq) && (distsq != 0)) {
								neighbor_count[i]++;
								const int row_index = i_index + counter;
								all_positions( row_index, 0 ) = sqrt( distsq );
								//all_positions(row_index, 1) = im(0);
								//all_positions(row_index, 2) = im(1);
								//all_positions(row_index, 3) = im(2);
								all_positions( row_index, 1 ) = imx;
								all_positions( row_index, 2 ) = imy;
								all_positions( row_index, 3 ) = imz;
								all_indices[row_index] = j;
								counter++;
							}
						}
					}
				}
			}
		}

		// Store cumulative neighbor counts.
		for (int i = 1; i < noa + 1; i++)
			cumulative_neighbor_count[i] += cumulative_neighbor_count[i - 1] + neighbor_count[i - 1];

		// Store relative positions.
		n_neighbors = cumulative_neighbor_count[noa];
		relative_positions = CPKMatrixD::Zero( n_neighbors, 4 );

		//structure_indices = Eigen::VectorXi::Zero(n_neighbors);
		//neighbor_species = Eigen::VectorXi::Zero(n_neighbors);
		structure_indices = std::vector<int>( n_neighbors, 0 );
		neighbor_species = std::vector<int>( n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < noa; i++) {
			const int n_neighbors = neighbor_count[i];
			const int rel_index = cumulative_neighbor_count[i];
			const int all_index = i * noa * sweep_no;
			for (int j = 0; j < n_neighbors; j++) {
				const int current_index = all_indices[all_index + j];
				structure_indices[rel_index + j] = current_index;
				neighbor_species[rel_index + j] = species[current_index];
				for (int k = 0; k < 4; k++)
					relative_positions( rel_index + j, k ) = all_positions( all_index + j, k );
			}
		}

	} else { // Non-periodic

		// Count the neighbors of each atom and compute the relative positions
		// of all candidate neighbors.
		//const int sweep_unit = 1;
		//const int sweep_no = sweep_unit * sweep_unit * sweep_unit;
		//CPKMatrixD all_positions = CPKMatrixD::Zero(noa * noa * sweep_no, 4);
		CPKMatrixD all_positions = CPKMatrixD::Zero( noa * noa, 4 );

		//std::vector<int> all_indices( noa * noa * sweep_no, 0 );
		std::vector<int> all_indices( noa * noa, 0 );

		const double cutoffsq = cutoff*cutoff;

		// Compute neighbor lists and relative positions.
PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < noa; i++) {

			const CPKVector3 pos_atom = wrapped_positions[i];
			//const int i_index = i * noa * sweep_no;
			const int i_index = i * noa;
			int counter = 0;

			for (int j = 0; j < noa; j++) {

				//CPKVectorD diff_curr = PK_VecDiff( wrapped_positions.GetRowVector(j), pos_atom );
				const double dx = wrapped_positions[j][0] - pos_atom[0];
				const double dy = wrapped_positions[j][1] - pos_atom[1];
				const double dz = wrapped_positions[j][2] - pos_atom[2];

				const double distsq = dx*dx + dy*dy + dz*dz;

				// Store coordinates and distance.
				if ((distsq < cutoffsq) && (distsq != 0)) {
					neighbor_count[i]++;
					const int row_index = i_index + counter;
					all_positions(row_index, 0) = sqrt( distsq );
					all_positions(row_index, 1) = dx;
					all_positions(row_index, 2) = dy;
					all_positions(row_index, 3) = dz;
					all_indices[row_index] = j;
					counter++;
				}
			}
		}

		// Store cumulative neighbor counts.
		for (int i = 1; i < noa + 1; i++)
			cumulative_neighbor_count[i] += cumulative_neighbor_count[i - 1] + neighbor_count[i - 1];

		// Store relative positions.
		n_neighbors = cumulative_neighbor_count[noa];
		relative_positions = CPKMatrixD::Zero(n_neighbors, 4);

		structure_indices = std::vector<int>( n_neighbors, 0 );
		neighbor_species = std::vector<int>( n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < noa; i++) {
			const int n_neighbors = neighbor_count[i];
			const int rel_index = cumulative_neighbor_count[i];
			//const int all_index = i * noa * sweep_no;
			const int all_index = i * noa;
			for (int j = 0; j < n_neighbors; j++) {
				const int current_index = all_indices[all_index + j];
				structure_indices[rel_index + j] = current_index;
				neighbor_species[rel_index + j] = species[current_index];
				for (int k = 0; k < 4; k++)
					relative_positions(rel_index + j, k) = all_positions(all_index + j, k);
			}
		}

	} // END IF non-periodic

	#ifdef PK_FLARE_DEBUG_NEIGHBORS

/*		pkprintf( PK_COL_WHITE, ">>> Structure::compute_neighbors() >>>\n" );
		for (int i = 0; i < noa; i++)
			pkprintf( "atom %3d/%d: neighbor_count = %3d, cumulative_neighbor_count = %5d\n",
				i+1, noa, neighbor_count[i], cumulative_neighbor_count[i] );
		pkprintf( PK_COL_WHITE, "<<< Structure::compute_neighbors() <<<\n" );*/

	#endif
	
	PK_TIMER_STOP_2( FLARE_compute_neighbors );
}



inline int PeriodicImage1D( double val, double mi, double ma ) {

	return (int)floor( (val-mi) / (ma-mi) );
}



std::vector<CPKVector3> Structure::wrap_positions() {

/*	// Convert Cartesian coordinates to relative coordinates.
	//CPKMatrixD relative_positions = (positions * this->cell_transpose) * this->cell_dot_inverse;
	CPKMatrixD relative_positions = PK_MatMatMul( PK_MatMatMul( positions, this->cell_transpose ), this->cell_dot_inverse );

	// Calculate wrapped relative coordinates by subtracting the floor.
	//CPKMatrixD relative_floor = relative_positions.array().floor();
	CPKMatrixD relative_floor( relative_positions.GetRows(), relative_positions.GetCols() );

	for (int c=0;c<relative_positions.GetCols();c++)
		for (int r=0;r<relative_positions.GetRows();r++)
			relative_floor(r,c) = floor( relative_positions(r,c) );

	//CPKMatrixD relative_wrapped = relative_positions - relative_floor;
	CPKMatrixD relative_wrapped = PK_MatDiff( relative_positions, relative_floor );

	//CPKMatrixD wrapped_positions = (relative_wrapped * this->cell_dot) * this->cell_transpose_inverse;
	CPKMatrixD wrapped_positions = PK_MatMatMul( PK_MatMatMul( relative_wrapped, this->cell_dot), this->cell_transpose_inverse );

	return wrapped_positions;*/


	std::vector<CPKVector3> wrapped_positions( noa );

	if (m_bPeriodic) {

		int n;

		for (int z=0;z<noa;z++) {

			CPKVector3 coord = cell_inverse * positions[z];

			n = PeriodicImage1D( coord[0], 0, 1.0 );
			if (n != 0)
				coord[0] -= n;

			n = PeriodicImage1D( coord[1], 0, 1.0 );
			if (n != 0)
				coord[1] -= n;

			n = PeriodicImage1D( coord[2], 0, 1.0 );
			if (n != 0)
				coord[2] -= n;

			wrapped_positions[z] = cell * coord;
		}

	} else // Non-periodic: Just copy positions
		wrapped_positions = positions;

	return wrapped_positions;
}



double Structure::get_single_sweep_cutoff() {

	const CPKVector3 vec1 = CPKVector3( cell(0,0), cell(0,1), cell(0,2) );
	const CPKVector3 vec2 = CPKVector3( cell(1,0), cell(1,1), cell(1,2) );
	const CPKVector3 vec3 = CPKVector3( cell(2,0), cell(2,1), cell(2,2) );

	double max_candidates[6];

	const double a_dot_b = vec1[0] * vec2[0] + vec1[1] * vec2[1] + vec1[2] * vec2[2];
	const double a_dot_c = vec1[0] * vec3[0] + vec1[1] * vec3[1] + vec1[2] * vec3[2];
	const double b_dot_c = vec2[0] * vec3[0] + vec2[1] * vec3[1] + vec2[2] * vec3[2];

	const double a = sqrt( vec1[0] * vec1[0] + vec1[1] * vec1[1] + vec1[2] * vec1[2] );
	const double b = sqrt( vec2[0] * vec2[0] + vec2[1] * vec2[1] + vec2[2] * vec2[2] );
	const double c = sqrt( vec3[0] * vec3[0] + vec3[1] * vec3[1] + vec3[2] * vec3[2] );

	max_candidates[0] = a * sqrt( 1.0 - pow( a_dot_b / (a * b), 2 ) );
	max_candidates[1] = b * sqrt( 1.0 - pow( a_dot_b / (a * b), 2 ) );
	max_candidates[2] = a * sqrt( 1.0 - pow( a_dot_c / (a * c), 2 ) );
	max_candidates[3] = c * sqrt( 1.0 - pow( a_dot_c / (a * c), 2 ) );
	max_candidates[4] = b * sqrt( 1.0 - pow( b_dot_c / (b * c), 2 ) );
	max_candidates[5] = c * sqrt( 1.0 - pow( b_dot_c / (b * c), 2 ) );

	double single_sweep_cutoff = max_candidates[0];

	for (int i = 0; i < 6; i++)
		if (max_candidates[i] < single_sweep_cutoff)
			single_sweep_cutoff = max_candidates[i];

	return single_sweep_cutoff;
}



double Structure::ReportMem( int depth ) {

	double ret = 0.0;
	int z;

	if (depth >= 0) {
		for (z=0;z<depth;z++)
			pkprintf( "    " );
		pkprintf( ">>> Structure >>>\n" );
	}

	ret += ReportMemVar_int( neighbor_count, "neighbor_count", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar_int( cumulative_neighbor_count, "cumulative_neighbor_count", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar_int( neighbor_species, "neighbor_species", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar_int( structure_indices, "structure_indices", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( species, "species", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( relative_positions, "relative_positions", (depth>=0)?(depth+1):(-1) );
/*	ret += ReportMemVar( positions, "positions", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( wrapped_positions, "wrapped_positions", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( energy, "energy", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( forces, "forces", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( stresses, "stresses", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( mean_efs, "mean_efs", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( variance_efs, "variance_efs", (depth>=0)?(depth+1):(-1) );
	ret += ReportMemVar( mean_contributions, "mean_contributions", (depth>=0)?(depth+1):(-1) );*/
	ret += ReportMemVar( local_uncertainties, "local_uncertainties", (depth>=0)?(depth+1):(-1) );

	if (depth >= 0) {
		for (z=0;z<depth;z++)
			pkprintf( "    " );
		pkprintf("    ### %d Descriptors:\n",(int)descriptors.size());
	}

	for (z=0;z<(int)descriptors.size();z++)
		ret += descriptors[z].ReportMem( ((depth>=0)&&(z==0))?(depth+1):(-1) );

	if (depth >= 0) {
		for (z=0;z<depth;z++)
			pkprintf( "    " );
		pkprintf("    ### Total %s\n",FormatBytes_MB(ret).c_str());
		for (z=0;z<depth;z++)
			pkprintf( "    " );
		pkprintf( "<<< Structure <<< Total %s\n", FormatBytes_MB(ret).c_str() );
	}

	return ret;
}




// END  #ifdef PK_BUILD_xxx
#endif


