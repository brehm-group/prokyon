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


const char *GetRevisionInfo_pk_math( unsigned int len ) {
	static char buf[ 256 ];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_math() {
	static char buf[ 256 ];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_math.h"

#include <algorithm>
#include <numeric>
#include <random>




/************************************************************************
***   CPKVector3 - A three-component double precision vector class   ***
************************************************************************/




void CPKVector3::PointRoot( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 point ) {

	double a, b;
	CPKVector3 vn;

	vn = CrossP( vec1, vec2 );

	const double & ax = vec1[ 0 ];
	const double & ay = vec1[ 1 ];
	const double & az = vec1[ 2 ];
	const double & bx = vec2[ 0 ];
	const double & by = vec2[ 1 ];
	const double & bz = vec2[ 2 ];
	const double & nx = vn[ 0 ];
	const double & ny = vn[ 1 ];
	const double & nz = vn[ 2 ];
	const double & px = point[ 0 ];
	const double & py = point[ 1 ];
	const double & pz = point[ 2 ];

	a = -((bz*ny*px - by*nz*px - bz*nx*py + bx*nz*py + by*nx*pz - bx*ny*pz)/(-az*by*nx + ay*bz*nx + az*bx*ny - ax*bz*ny - ay*bx*nz + ax*by*nz));
	b = -((az*ny*px - ay*nz*px - az*nx*py + ax*nz*py + ay*nx*pz - ax*ny*pz)/( az*by*nx - ay*bz*nx - az*bx*ny + ax*bz*ny + ay*bx*nz - ax*by*nz));

	*this = vec1*a + vec2*b;
}




double Dihedral( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 norm, bool absolute ) {

	CPKVector3 p1, p2;
	CPKVector3 t1, t2;
	double f;

	p1 = CrossP( norm, vec1 );
	p2 = CrossP( norm, p1 );
	if ((p1.GetLength() == 0) || (p2.GetLength() == 0)) {
		pkprintf_err( "Error in Dihedral().\n" );
		return -1.0;
	}
	t1.PointRoot( p1, p2, vec1 );
	t2.PointRoot( p1, p2, vec2 );
	f = Angle( t1, t2 );
	if (!absolute) {
		if (fabs( Angle( p1, t2 ) ) > Pi/2.0)
			f = -f;
	}
	return f;
}




double DihedralSimple( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 vec3, CPKVector3 vec4 ) {

/*	CPKVector3 e12, e23, e34;


	e12 = vec2-vec1;
	e12.Normalize();
	e23 = vec3-vec2;
	e23.Normalize();
	e34 = vec4-vec3;
	e34.Normalize();

	return acos( DotP( CrossP(e12,e23), CrossP(e23,e34) ) / sin(Angle(vec1-vec2,vec3-vec2)) / sin(Angle(vec2-vec3,vec4-vec3)) );*/

	return Dihedral( vec1-vec2, vec4-vec3, vec3-vec2, false );
}




CPKVector3 PointFromRAD( CPKVector3 r1, CPKVector3 r2, CPKVector3 r3, double r, double a, double d ) {

	CPKVector3 res, d1, d2, d3;

	d1 = r2 - r1;
	d2 = r3 - r2;
	d3 = CrossP( d1, d2 );
	d1.Normalize();
	d2 = d2 - DotP( d2, d1 ) * d1;
	d2.Normalize();
	d3.Normalize();
	res = r1 + r * ( (double)cos( a ) * d1 + (double)(sin( a ) * cos( d )) * d2 + (double)(sin( a ) * sin( d )) * d3);

	return res;
}




void PointRootCoefficients( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 point, double & a, double & b ) {

	CPKVector3 vn;

	vn = CrossP( vec1, vec2 );

	const double & ax = vec1[ 0 ];
	const double & ay = vec1[ 1 ];
	const double & az = vec1[ 2 ];
	const double & bx = vec2[ 0 ];
	const double & by = vec2[ 1 ];
	const double & bz = vec2[ 2 ];
	const double & nx = vn[ 0 ];
	const double & ny = vn[ 1 ];
	const double & nz = vn[ 2 ];
	const double & px = point[ 0 ];
	const double & py = point[ 1 ];
	const double & pz = point[ 2 ];

	a = -((bz*ny*px - by*nz*px - bz*nx*py + bx*nz*py + by*nx*pz - bx*ny*pz)/(-az*by*nx + ay*bz*nx + az*bx*ny - ax*bz*ny - ay*bx*nz + ax*by*nz));
	b = -((az*ny*px - ay*nz*px - az*nx*py + ax*nz*py + ay*nx*pz - ax*ny*pz)/( az*by*nx - ay*bz*nx - az*bx*ny + ax*bz*ny + ay*bx*nz - ax*by*nz));
}








/************************************************************
***   CPKMatrix3 - A 3x3 double-precision matrix class   ***
************************************************************/




void CPKMatrix3::AlignmentMatrix( const CPKVector3 & vec1, const CPKVector3 & vec2 ) {

	CPKMatrix3 mat, mat2;
	CPKVector3 vectemp, vecx, vecy, vec2n, vectemp2;
	double a;

	vecx[ 0 ] = 1.0;
	vecx[ 1 ] = 0.0;
	vecx[ 2 ] = 0.0;
	vecy[ 0 ] = 0.0;
	vecy[ 1 ] = 1.0;
	vecy[ 2 ] = 0.0;

	// Zu erst vec1 auf X drehen
	vectemp = CrossP( vec1, vecx );
	if (vectemp.GetLength() != 0) {
		vectemp.Normalize();
		a = Angle( vec1, vecx );
		mat.RotMat( vectemp, a );
	} else
		mat.Unity();

	vec2n = mat*vec2;

	if ((vec2-vec1).GetLength() < 0.0001) {
		*this = mat;
		return;
	}

	vectemp2[ 0 ] = 0;
	vectemp2[ 1 ] = vec2n[ 1 ];
	vectemp2[ 2 ] = vec2n[ 2 ];

	a = Angle( vectemp2, vecy );
	
	if (vectemp2.GetLength() == 0) {
		pkprintf_err( "\nAlignmentMatrix(): Error caught.\n\n" );
		a = Pi/2.0;
	}

	if (vec2n[ 2 ] > 0)
		a = -a; 
	
	mat2.RotMat( vecx, a );

	*this = mat2*mat;
}




bool CPKMatrix3::Invert() {

	const double & a11 = GetAt( 0, 0 );
	const double & a12 = GetAt( 0, 1 );
	const double & a13 = GetAt( 0, 2 );
	const double & a21 = GetAt( 1, 0 );
	const double & a22 = GetAt( 1, 1 );
	const double & a23 = GetAt( 1, 2 );
	const double & a31 = GetAt( 2, 0 );
	const double & a32 = GetAt( 2, 1 );
	const double & a33 = GetAt( 2, 2 );

	CPKMatrix3 t;
	double det;

	det =  a11 * (a33*a22 - a32*a23)
	     - a21 * (a33*a12 - a32*a13)
	     + a31 * (a23*a12 - a22*a13);

	if (det == 0) {
		//pkprintf_err( "CPKMatrix3::Invert(): Failed - matrix is singular.\n" );
		return false;
	}

	t.GetAt( 0, 0 ) =  (a33*a22 - a32*a23);
	t.GetAt( 0, 1 ) = -(a33*a12 - a32*a13);
	t.GetAt( 0, 2 ) =  (a23*a12 - a22*a13);
	t.GetAt( 1, 0 ) = -(a33*a21 - a31*a23);
	t.GetAt( 1, 1 ) =  (a33*a11 - a31*a13);
	t.GetAt( 1, 2 ) = -(a23*a11 - a21*a13);
	t.GetAt( 2, 0 ) =  (a32*a21 - a31*a22);
	t.GetAt( 2, 1 ) = -(a32*a11 - a31*a12);
	t.GetAt( 2, 2 ) =  (a22*a11 - a21*a12);

	t *= 1.0/det;

	*this = t;

	return true;
}



/********************************************************************
***   CPKVectorN - A N-component double precision matrix class   ***
********************************************************************/





/***********************************************************************
***   CPKMatrixMN - A MxN-component double precision matrix class   ***
***********************************************************************/




CPKMatrixMN TensorProduct( const CPKVectorN & vec1, const CPKVectorN & vec2 ) {
	int zr, zc;
	CPKMatrixMN tm = CPKMatrixMN( vec1.GetDim(), vec2.GetDim() );
	for (zr=0;zr<vec1.GetDim();zr++)
		for (zc=0;zc<vec2.GetDim();zc++)
			tm( zr, zc ) = vec1[ zr ] * vec2[ zc ];
	return tm;
}




CPKMatrixMN Transpose( const CPKMatrixMN & m ) {
	int z1, z2;
	CPKMatrixMN r = CPKMatrixMN( m.GetCols(), m.GetRows() );
	for (z1=0;z1<m.GetRows();z1++)
		for (z2=0;z2<m.GetCols();z2++)
			r.GetAt( z2, z1 ) = m.GetAt( z1, z2 );
	return r;
}




/*********************************************************************************
***   CPKEllipsoid - A class for computations on generic 3D ellipsoids        ***
*********************************************************************************/


CPKEllipsoid::CPKEllipsoid() {

	// Initialize as unit sphere
	m_vaVectors[ 0 ] = CPKVector3( 1.0, 0.0, 0.0 );
	m_vaVectors[ 1 ] = CPKVector3( 0.0, 1.0, 0.0 );
	m_vaVectors[ 2 ] = CPKVector3( 0.0, 0.0, 1.0 );
	m_faExtent[ 0 ] = 1.0;
	m_faExtent[ 1 ] = 1.0;
	m_faExtent[ 2 ] = 1.0;
}




CPKEllipsoid::~CPKEllipsoid() {
}




void CPKEllipsoid::Initialize( CPKVector3 va, CPKVector3 vb, CPKVector3 vc, double ra, double rb, double rc ) {

	int z, z2, i;
	double tf;
	CPKVector3 tv;

	m_vaVectors[ 0 ] = va;
	m_vaVectors[ 1 ] = vb;
	m_vaVectors[ 2 ] = vc;

	m_faExtent[ 0 ] = ra;
	m_faExtent[ 1 ] = rb;
	m_faExtent[ 2 ] = rc;

	// Sort descending by extent
	for (z=0;z<2;z++) {
		tf = 0;
		i = -1;
		for (z2=z;z2<3;z2++) {
			if (m_faExtent[ z2 ] > tf) {
				tf = m_faExtent[ z2 ];
				i = z2;
			}
		}
		if (i == -1) {
			pkprintf_err( "\nCPKEllipsoid::Initialize(): Internal error.\n\n" );
			PKABORT;
		}
		if (i != z) {
			tf = m_faExtent[ z ];
			m_faExtent[ z ] = m_faExtent[ i ];
			m_faExtent[ i ] = tf;
			tv = m_vaVectors[ z ];
			m_vaVectors[ z ] = m_vaVectors[ i ];
			m_vaVectors[ i ] = tv;
		}
	}

	m_mFromOrtho( 0, 0 ) = m_vaVectors[ 0 ][ 0 ];
	m_mFromOrtho( 1, 0 ) = m_vaVectors[ 0 ][ 1 ];
	m_mFromOrtho( 2, 0 ) = m_vaVectors[ 0 ][ 2 ];
	m_mFromOrtho( 0, 1 ) = m_vaVectors[ 1 ][ 0 ];
	m_mFromOrtho( 1, 1 ) = m_vaVectors[ 1 ][ 1 ];
	m_mFromOrtho( 2, 1 ) = m_vaVectors[ 1 ][ 2 ];
	m_mFromOrtho( 0, 2 ) = m_vaVectors[ 2 ][ 0 ];
	m_mFromOrtho( 1, 2 ) = m_vaVectors[ 2 ][ 1 ];
	m_mFromOrtho( 2, 2 ) = m_vaVectors[ 2 ][ 2 ];

	m_mToOrtho = m_mFromOrtho;
	m_mToOrtho.Invert();
}




/*********************************************************************************
***   This part of the source code is adapted from                             ***
***   www.geometrictools.com/Documentation/DistancePointEllipseEllipsoid.pdf   ***
*********************************************************************************/



void CPKEllipsoid::PointRootDistance(
		CPKVector3 point,
		CPKVector3 & root,
		double *distance
	) {

	// Requires m_faExtent[ 0 ] >= m_faExtent[ 1 ] >= m_faExtent[ 2 ] > 0
	// and y0, y1, y2 >= 0

	double x0, x1, x2;
	double y0, y1, y2;
	CPKVector3 v, v2;

	v = m_mToOrtho * point;

	y0 = fabs( v[ 0 ] );
	y1 = fabs( v[ 1 ] );
	y2 = fabs( v[ 2 ] );

	double z0 = y0 / m_faExtent[ 0 ];
	double z1 = y1 / m_faExtent[ 1 ];
	double z2 = y2 / m_faExtent[ 2 ];
	double g = Sqr( z0 ) + Sqr( z1 ) + Sqr( z2 ) - 1;

	if (g != 0) {

		double r0 = Sqr( m_faExtent[ 0 ] / m_faExtent[ 2 ] );
		double r1 = Sqr( m_faExtent[ 1 ] / m_faExtent[ 2 ] );
		double sbar = GetRoot( r0, r1, z0, z1, z2, g ) ;

		x0 = r0 * y0 / (sbar + r0);
		x1 = r1 * y1 / (sbar + r1);
		x2 = y2 / (sbar + 1);

		if (distance != NULL) {
			*distance = sqrt( Sqr( x0 - y0 ) + Sqr( x1 - y1 ) + Sqr( x2 - y2 ) );

			if (pow2( y0 )/pow2( m_faExtent[ 0 ] ) + pow2( y1 )/pow2( m_faExtent[ 1 ] ) + pow2( y2 )/pow2( m_faExtent[ 2 ] ) < 1.0)
				*distance *= -1.0;
		}

	} else {

		x0 = y0;
		x1 = y1;
		x2 = y2;

		if (distance != NULL)
			*distance = 0;
	}

	if (v[ 0 ] < 0)
		v2[ 0 ] = -x0;
	else
		v2[ 0 ] = x0;
	if (v[ 1 ] < 0)
		v2[ 1 ] = -x1;
	else
		v2[ 1 ] = x1;
	if (v[ 2 ] < 0)
		v2[ 2 ] = -x2;
	else
		v2[ 2 ] = x2;

	root = m_mFromOrtho * v2;
}




double CPKEllipsoid::GetRoot( double r0, double r1, double z0, double z1, double z2, double g ) {

	double n0 = r0 * z0;
	double n1 = r1 * z1;
	double s0 = z2 - 1;
	double s1 = ( (g < 0) ? 0 : (sqrt( Sqr( n0 ) + Sqr( n1 ) + Sqr( z2 ) ) - 1) );
	double s = 0;

	for (int i = 0 ; i < 1000 ; ++i ) {

		s = (s0 + s1) / 2 ;
		if ((s == s0) || (s == s1))
			break;
		double ratio0 = n0 / (s + r0);
		double ratio1 = n1 / (s + r1);
		double ratio2 = z2 / (s + 1);
		g = Sqr( ratio0 ) + Sqr( ratio1 ) + Sqr( ratio2 ) - 1;
		if (g > 0)
			s0 = s;
		else if (g < 0)
			s1 = s;
		else
			break;
	}
	return s;
}





bool Assignment_Solve_Hungarian( const CPKMatrixMN & dist, std::vector<int> & assignment, double & distsum ) {

	// Source:
	// http://e-maxx.ru/algo/assignment_hungary#6
	// https://zafar.cc/2017/7/19/hungarian-algorithm/

	int m, n, i, i0, j, j0=0, j1=0, z;
	double cur, delta;
	std::vector<int> p, way;
	std::vector<double> u, v, minv;
	std::vector<char> used;


	m = (int)dist.GetRows();
	n = (int)dist.GetCols();

	if (m != n) {
		pkprintf_err( "\nAssignment_Solve_Hungarian(): Error: Can currently only handle square distance matrices.\n\n" );
		return false;
	}

	p.resize( m+1 );
	way.resize( m+1 );
	u.resize( m+1 );
	v.resize( m+1 );
	minv.resize( m+1 );
	used.resize( m+1 );

	for (z=0;z<m+1;z++) {
		p[ z ] = 0;
		way[ z ] = 0;
		u[ z ] = 0;
		v[ z ] = 0;
	}

	for (i=1;i<=n;i++) {
		p[ 0 ] = i;
		j0 = 0;
		for (z=0;z<m+1;z++) {
			minv[ z ] = 1.0e30;
			used[ z ] = 0;
		}
		do {
			used[ j0 ] = 1;
			i0 = p[ j0 ];
			delta = 1.0e30;
			for (j=1;j<=m;j++) {
				if (used[ j ] == 0) {
					cur = dist( i0-1, j-1 ) - u[ i0 ] - v[ j ];
					if (cur < minv[ j ]) {
						minv[ j ] = cur;
						way[ j ] = j0;
					}
					if (minv[ j ] < delta) {
						delta = minv[ j ];
						j1 = j;
					}
				}
			}
			for (j=0;j<=m;j++) {
				if (used[ j ] != 0) {
					u[p[ j ]] += delta;
					v[ j ] -= delta;
				} else
					minv[ j ] -= delta;
			}
			j0 = j1;
		} while (p[ j0 ] != 0);
		do {
			j1 = way[ j0 ];
			p[ j0 ] = p[ j1 ];
			j0 = j1;
		} while (j0 != 0);
	}

	assignment.resize( dist.GetRows() );
	for (z=0;z<m;z++)
		assignment[ z ] = p[ z+1 ] - 1;

	distsum = -v[ 0 ];

	return true;
}




/**********************************************************
***   Solve a linear system based on LU decomposition   ***
**********************************************************/


#define TINY 1.0e-20 // A small number.


bool ludcmp( double **a, int n, int *indx, double *d ) {

/* Given a matrix a[1..n][1..n], this routine replaces it by the LU decomposition of a rowwise
permutation of itself. a and n are input. a is output, arranged as in equation (2.3.14) above;
indx[1..n] is an output vector that records the row permutation effected by the partial
pivoting; d is output as +/-1 depending on whether the number of row interchanges was even
or odd, respectively. This routine is used in combination with lubksb to solve linear equations
or invert a matrix. */

	int i,imax,j,k;
	double big,dum,sum,temp;
	double *vv; // vv stores the implicit scaling of each row.


	imax = -1; // Avoid compiler warning

	//vv=new double[n+1];
	PK_NEW_ARRAY( vv, double, n+1 );
	*d=1.0; // No row interchanges yet.
	for (i=1;i<=n;i++) { // Loop over rows to get the implicit scaling information.
		big=0.0; 
		for (j=1;j<=n;j++)
			if ((temp=fabs(a[ i ][ j ])) > big) big=temp;
		if (big == 0.0) {
			pkprintf_err( "\nError: Singular matrix in routine ludcmp.\n\n" );
			delete[  ] vv;
			return false;
		}
		// No nonzero largest element.
		vv[ i ]=1.0/big; // Save the scaling.
	}
	for (j=1;j<=n;j++) { // This is the loop over columns of Crout's method.
		for (i=1;i<j;i++) { // This is equation (2.3.12) except for i = j.
			sum=a[ i ][ j ];
			for (k=1;k<i;k++) sum -= a[ i ][ k ]*a[ k ][ j ];
			a[ i ][ j ]=sum;
		}
		big=0.0; // Initialize for the search for largest pivot element.
		for (i=j;i<=n;i++) { // This is i = j of equation (2.3.12) and i = j+1. . .N of equation (2.3.13).
			sum=a[ i ][ j ]; 
			for (k=1;k<j;k++)
				sum -= a[ i ][ k ]*a[ k ][ j ];
			a[ i ][ j ]=sum;
			if ( (dum=vv[ i ]*fabs(sum)) >= big) {
				// Is the figure of merit for the pivot better than the best so far?
				big=dum;
				imax=i;
			}
		}
		if (j != imax) { // Do we need to interchange rows?
			for (k=1;k<=n;k++) { // Yes, do so...
				dum=a[ imax ][ k ];
				a[ imax ][ k ]=a[ j ][ k ];
				a[ j ][ k ]=dum;
			}
			*d = -(*d); // ...and change the parity of d.
			vv[ imax ]=vv[ j ]; // Also interchange the scale factor.
		}
		indx[ j ]=imax;
		if (a[ j ][ j ] == 0.0) a[ j ][ j ]=TINY;
		// If the pivot element is zero the matrix is singular (at least to the precision of the
		// algorithm). For some applications on singular matrices, it is desirable to substitute
		// TINY for zero.
		if (j != n) { // Now, finally, divide by the pivot element.
			dum=1.0/(a[ j ][ j ]);
			for (i=j+1;i<=n;i++) a[ i ][ j ] *= dum;
		}
	} // Go back for the next column in the reduction.
	delete[  ] vv;
	return true;
}




void lubksb( double **a, int n, int *indx, double b[  ] ) {

/* Solves the set of n linear equations A*X = B. Here a[1..n][1..n] is input, not as the matrix
A but rather as its LU decomposition, determined by the routine ludcmp. indx[1..n] is input
as the permutation vector returned by ludcmp. b[1..n] is input as the right-hand side vector
B, and returns with the solution vector X. a, n, and indx are not modified by this routine
and can be left in place for successive calls with different right-hand sides b. This routine takes
into account the possibility that b will begin with many zero elements, so it is efficient for use
in matrix inversion. */

	int i,ii=0,ip,j;
	double sum;


	for (i=1;i<=n;i++) {
		// When ii is set to a positive value, it will become the
		// index of the first nonvanishing element of b. We now
		// do the forward substitution, equation (2.3.6). The
		// only new wrinkle is to unscramble the permutation
		// as we go.
		ip=indx[ i ];
		sum=b[ ip ];
		b[ ip ]=b[ i ];
		if (ii)
			for (j=ii;j<=i-1;j++) sum -= a[ i ][ j ]*b[ j ];
		else if (sum) ii=i; // A nonzero element was encountered, so from now on we will have to do the sums in the loop above.
			b[ i ]=sum;
	}
	for (i=n;i>=1;i--) { // Now we do the backsubstitution, equation (2.3.7).
		sum=b[ i ];
		for (j=i+1;j<=n;j++) sum -= a[ i ][ j ]*b[ j ];
		b[ i ]=sum/a[ i ][ i ]; // Store a component of the solution vector X.
	} // All done!
}




bool SolveLinearLU( const CPKMatrixMN & a, const CPKVectorN & b, CPKVectorN & x ) {

	double **ta;
	double *tb, d;
	int *indx;
	PK_INT_TYPE z, z2, n;
	bool ret=true;


	if ((a.GetCols() != b.GetDim()) || (a.GetRows() != b.GetDim())) {
		pkprintf_err( "\nSolveLinearLU(): Error: Dimension mismatch (matrix " PK_PF_I " x " PK_PF_I ", vector " PK_PF_I ").\n\n",
			a.GetCols(), a.GetRows(), b.GetDim() );
		return false;
	}

	n = a.GetCols();

	//ta = new double*[n+1];
	//tb = new double[n+1];
	//indx = new int[n+1];
	PK_NEW_ARRAY( ta, double*, n+1 );
	PK_NEW_ARRAY( tb, double, n+1 );
	PK_NEW_ARRAY( indx, int, n+1 );
	for (z=0;z<n;z++) {
		//ta[z+1] = new double[n+1];
		PK_NEW_ARRAY( ta[z+1], double, n+1 );
		for (z2=0;z2<n;z2++)
			ta[z+1][z2+1] = a(z,z2);
		tb[z+1] = b[ z ];
	}

	if (!ludcmp( ta, (int)n, indx, &d )) {
		ret = false;
		goto _end;
	}

	lubksb( ta, (int)n, indx, tb );

	if (x.GetDim() != n)
		x = CPKVectorN( n );

	for (z=0;z<n;z++)
		x[ z ] = tb[z+1];

_end:
	delete[  ] indx;
	delete[  ] tb;
	for (z=0;z<n;z++)
		delete[  ] ta[z+1];
	delete[  ] ta;

	return ret;
}






/* QR Least-Squares Solver with Column Pivoting
 * 
 * Note: This code will overwrite the input matrix! Create a copy if needed.
 *
 * Implemented in ANSI C. To compile with gcc: gcc -o qr_fact qr_fact.c -lm
 *
 * Author: Michael Mazack, <mazack @ yahoo . com>
 *
 * Date: April 27th, 2010
 *
 * License: Public Domain. Redistribution and modification without 
 * restriction is granted. If you find this code helpful, please let me know.
 */




void QR_swap_cols( int *p, int i, int j ) {

	int temp;
	temp = p[ i ];
	p[ i ] = p[ j ];
	p[ j ] = temp;
}




void QR_back_solve( double **mat, double *rhs, int rows, int cols, double *sol, int *p ) {

	int i, j, bottom;
	double sum;

	UNUSED(cols);
	bottom = 0;

	/* Fill the solution with zeros initially. */
	for (i = 0; i < cols; i++)
		sol[ i ] = 0.0;

	/* Find the first non-zero row from the bottom and start solving from here. */
	for (i = rows - 1; i >= 0; i--)
		if (fabs(mat[ i ][p[cols - 1]]) > 1.0e-7) {
			bottom = i;
			break;
		}

	/* Standard back solving routine starting at the first non-zero diagonal. */
	for (i = bottom; i >= 0; i--) {
		sum = 0.0;

		for (j = cols - 1; j >= 0; j--)
			if (j > i)
				sum += sol[p[ j ]]*mat[ i ][p[ j ]];

		if (mat[ i ][p[ i ]] > 1.0e-7)
			sol[p[ i ]] = (rhs[ i ] - sum)/mat[ i ][p[ i ]];
		else
			sol[p[ i ]] = 0.0;
	}
}




void QR_householder( double **mat, int rows, int cols, int row_pos, int col_pos, double *result ) {

	int i;
	double norm;

	UNUSED(cols);

	norm = 0;
	for (i = row_pos; i < rows; i++)
		norm += mat[ i ][col_pos]*mat[ i ][col_pos];

	if (norm == 0)
		return;

	norm = sqrt( norm );

	result[ 0 ] = (mat[row_pos][col_pos] - norm);

	for (i = 1; i < (rows - row_pos); i++)
		result[ i ] = mat[i+row_pos][col_pos];

	norm = 0;
	for (i = 0; i < (rows - row_pos); i++)
		norm += result[ i ]*result[ i ];

	if (norm == 0)
		return;

	norm = sqrt( norm );

	for (i = 0; i < (rows - row_pos); i++)
		result[ i ] *= (1.0/norm);
}




void QR_apply_householder( double **mat, double *rhs, int rows, int cols, double *house, int row_pos, int *p ) {

	int i, j, k, n;
	double sum;
	double **hhmat;
	double **mat_cpy;
	double *rhs_cpy;

	// Get the dimensions for the Q matrix.
	n = rows - row_pos;

	// Allocate memory.
	hhmat = (double**)malloc( sizeof(double *)*n );
	if (hhmat == NULL)
		abort();
	for (i = 0; i < n; i++) {
		hhmat[ i ] = (double*)malloc( sizeof(double)*n );
		if (hhmat[ i ] == NULL)
			abort();
	}

	mat_cpy = (double**)malloc( sizeof(double *)*rows );
	if (mat_cpy == NULL)
		abort();
	for (i = 0; i < rows; i++) {
		mat_cpy[ i ] = (double*)malloc( sizeof(double)*cols );
		if (mat_cpy[ i ] == NULL)
			abort();
	}

	rhs_cpy = (double*)malloc( sizeof(double )*rows );
	if (rhs_cpy == NULL)
		abort();

	// Copy the matrix.
	for (i = 0; i < rows; i++)
		for (j = 0; j < cols; j++)
			mat_cpy[ i ][ j ] = mat[ i ][ j ];

	// Copy the right hand side.
	for (i = 0; i < rows; i++)
		rhs_cpy[ i ] = rhs[ i ];

	// Build the Q matrix from the Householder transform.
	for (j = 0; j < n; j++)
		for (i = 0; i < n; i++)
			if (i != j)
				hhmat[ i ][ j ] = -2.0*house[ j ]*house[ i ];
			else
				hhmat[ i ][ j ] = 1.0 - 2.0*house[ j ]*house[ i ];

	// Multiply by the Q matrix.
	for (k = 0; k < cols; k++)
		for (j = 0; j < n; j++) {
			sum = 0.0;
			for (i = 0; i < n; i++)
				sum += hhmat[ j ][ i ]*mat_cpy[i + row_pos][p[ k ]];

			mat[j + row_pos][p[ k ]] = sum;
		}

	// Multiply the rhs by the Q matrix.
	for (j = 0; j < n; j++) {
		sum = 0.0;
		for (i = 0; i < n; i++)
			sum += hhmat[ i ][ j ]*rhs_cpy[i + row_pos];

		rhs[j + row_pos] = sum;
	}

	// Collect garbage.
	for (i = 0; i < (rows - row_pos); i++)
		free( hhmat[ i ] );

	for (i = 0; i < rows; i++)
		free( mat_cpy[ i ] );

	free( hhmat );
	free( mat_cpy );
	free( rhs_cpy );
}




int QR_get_next_col( double **mat, int rows, int cols, int row_pos, int *p ) {

	int i, j, max_loc;
	double *col_norms;
	double max;

	max_loc = -1;
	col_norms = (double*)malloc( sizeof(double)*cols );
	if (col_norms == NULL)
		abort();

	// Compute the norms of the sub columns.
	for (j = 0; j < cols; j++) {
		col_norms[ j ] = 0;

		for (i = row_pos; i < rows; i++)
			col_norms[ j ] += mat[ i ][p[ j ]]*mat[ i ][p[ j ]];
	}

	// Find the maximum location.
	max = 1.0e-7;
	for (i = 0; i < cols; i++)
		if (col_norms[ i ] > max) {
			max = col_norms[ i ];
			max_loc = i;
		}

	// Collect garbge and return.
	free( col_norms );  
	return max_loc;
}




/* The star of the show. A QR least-squares solving routine for x = A\b.
 *
 * First argument : The row-major matrix (2D array), A.
 * Second argument: The right-hand side vector, b.
 * Third argument : The solution vector, x.
 * Fourth argument: The number of rows in A.
 * Fifth argument : The number of columns in A.
 *
 * WARNING: This routine will overwrite the matrix A and the right-hand side
 * vector b. In other words, A*x = b is solved using QR least-squares with, 
 * column pivoting, but neither the A nor b are what you started with. However,
 * the solution x corresponds to the solution of both the modified and original
 * systems. Please be aware of this.
 */
void QR_least_squares( double **mat, double *rhs, double *sol, int rows, int cols ) {

	int i, max_loc;
	int *p;
	double *v;

	/* Allocate memory for index vector and Householder transform vector. */
	p = (int*)malloc( sizeof(int)*cols );
	v = (double*)malloc( sizeof(double)*rows );
	if ((p == NULL) || (v == NULL))
		abort();

	/* Initial permutation vector. */
	for (i = 0; i < cols; i++)
		p[ i ] = i;

	/* Apply rotators to make R and Q'*b */
	for (i = 0; i < cols; i++) {
		//pkprintf( "@%d/%d...\n", i, cols );
		max_loc = QR_get_next_col( mat, rows, cols, i, p );
		if (max_loc >= 0)
			QR_swap_cols( p, i, max_loc );

		QR_householder( mat, rows, cols, i, p[ i ], v );
		QR_apply_householder( mat, rhs, rows, cols, v, i, p );
	}

	/* Back solve Rx = Q'*b */
	QR_back_solve( mat, rhs, rows, cols, sol, p );

	/* Collect garbage. */
	free( p );
	free( v );
}




/* A very simple matrix vector product routine. */
void QR_mat_vec( double **mat, int rows, int cols, double *vec, double *rhs ) {

	int i, j;
	double sum;

	for (i =  0; i < rows; i++) {

		sum = 0.0;
		for (j = 0; j < cols; j++)
			sum += mat[ i ][ j ]*vec[ j ];

		rhs[ i ] = sum;
	}
}




/* Simple routine for displaying a matrix. */
void QR_display_mat( double **mat, int rows, int cols, int *p ) {

	int i, j;

	for (i = 0; i < rows; i++) {

		for (j = 0; j < cols; j++)
			if (p != NULL)
				pkprintf( "\t%-3.5f ", mat[ i ][p[ j ]] );
			else
				pkprintf( "\t%-3.5f ", mat[ i ][ j ] );

		pkprintf( "\n" );
	}

	pkprintf( "\n" );
}




/* Simple routine for displaying a vector. */
void QR_display_vec( double *vec, int rows, int *p ) {

	int i;

	for (i = 0; i < rows; i++)
		if (p != NULL)
			pkprintf( "\t%-3.5f\n", vec[p[ i ]] );
		else
			pkprintf( "\t%-3.5f\n", vec[ i ] );

	pkprintf( "\n" );
}




int QR_Test() {

	int i, j;

	/* Variables for the matrix, the right hand side, the solution, and copies. */
	double **A, **B;
	double *b, *c, *d;
	double *x;

	/* The residual. */
	double r;

	/* Dimensions for our matrix and vectors. */
	int M = 6;
	int N = 3;

	/* Allocate memory of the matrices and vectors. */
	A = (double**)malloc( sizeof(double *)*M );
	B = (double**)malloc( sizeof(double *)*M );
	b = (double*)malloc( sizeof(double)*M );
	c = (double*)malloc( sizeof(double)*M );
	d = (double*)malloc( sizeof(double)*M );
	x = (double*)malloc( sizeof(double)*N );

	if ((A == NULL) || (B == NULL) || (b == NULL) || (c == NULL) || (d == NULL) || (x == NULL))
		abort();

	/* Use a 2D array for the matrices. */
	for(i = 0; i < M; i++) {
		A[ i ] = (double*)malloc( sizeof(double)*N );
		B[ i ] = (double*)malloc( sizeof(double)*N );
		if ((A[ i ] == NULL) || (B[ i ] == NULL))
			abort();
	}

	/* Assign the matrix and the right hand side. Notice the format. */
	A[ 0 ][ 0 ] = 1;   A[ 0 ][ 1 ] = 2;   A[ 0 ][ 2 ] = 3;    b[ 0 ] = 3; 
	A[ 1 ][ 0 ] = 4;   A[ 1 ][ 1 ] = 5;   A[ 1 ][ 2 ] = 6;    b[ 1 ] = 9; 
	A[ 2 ][ 0 ] = 7;   A[ 2 ][ 1 ] = 8;   A[ 2 ][ 2 ] = 9;    b[ 2 ] = 15; 
	A[ 3 ][ 0 ] = 10;  A[ 3 ][ 1 ] = 11;  A[ 3 ][ 2 ] = 12;   b[ 3 ] = 22; 
	A[ 4 ][ 0 ] = 13;  A[ 4 ][ 1 ] = 14;  A[ 4 ][ 2 ] = 15;   b[ 4 ] = 27; 
	A[ 5 ][ 0 ] = 16;  A[ 5 ][ 1 ] = 17;  A[ 5 ][ 2 ] = -5;   b[ 5 ] = 33;

	/* Copy the matrix A into B since the QR routine will overwrite A. */
	for(i = 0; i < M; i++)
		for(j = 0; j < N; j++)
			B[ i ][ j ] = A[ i ][ j ];  

	/* Copy the vector b into d since the QR routine will overwrite b. */
	for(i = 0; i < M; i++)
		d[ i ] = b[ i ];

	pkprintf( "\n" );
	pkprintf( "--------------------------------------------\n" );
	pkprintf( "QR Least-Squares Solver with Column-Pivoting\n" );
	pkprintf( "--------------------------------------------\n" );

	pkprintf( "Matrix A: \n" );
	QR_display_mat( A, M, N, NULL );

	pkprintf( "Right-hand side b: \n" );
	QR_display_vec( b, M, NULL );

	/* Solve the least squares problem x = A\b. */
	QR_least_squares( A, b, x, M, N );

	pkprintf( "Solution x: \n" );
	QR_display_vec( x, N, NULL );

	/* Use the copies of the initial matrix and vector to get the right hand side
	* which corresponds to the least squares solution. */
	QR_mat_vec( B, M, N, x, c );

	pkprintf( "Matrix-vector product A*x: \n" );
	QR_display_vec( c, M, NULL );

	/* Compute the 2-norm of the difference between the original right hand side
	* and the right hand side computed from the least squares solution. */
	r = 0.0;
	for(i = 0; i < M; i++)
		r += (c[ i ] - d[ i ])*(c[ i ] - d[ i ]);
	r = sqrt( r );

	pkprintf( "Least squares residual: r = %f\n", r );
	pkprintf( "\n" );

	/* Collect garbage. */
	for(i = 0; i < M; i++) {
		free( A[ i ] );
		free( B[ i ] );
	}

	/* Collect more garbage. */
	free( A );
	free( B );
	free( b );
	free( c );
	free( d );
	free( x );

	return 0;
}




/***************************************************************************************************
****    
****    Ridder's method for numerical derivatives
****
****    https://www.foo.be/docs-free/Numerical_Recipe_In_C/c5-7.pdf
****    
****    http://ceres-solver.org/numerical_derivatives.html
****    
****    https://justindomke.wordpress.com/2017/04/22/you-deserve-better-than-two-sided-finite-differences/
****    
****    https://arxiv.org/pdf/1902.09058
****    
***************************************************************************************************/



bool Derivative_Ridder( double (*func)(double), double x, double h, double & result, double *err, int *nevals ) {

	const int ntab = 10; // Sets maximum size of tableau.
	const double con = 1.4; // Stepsize is decreased by CON at each iteration
	const double safe = 2.0; // Return when error is SAFE worse than the best so far.

	const double con2 = con * con;
	double a[ntab*ntab];
	double hh, fac, errt, terr;
	int i, j;

	if (h == 0) {
		pkprintf_err( "\nDerivative_Ridder(): Error: h == 0.\n\n" );
		return false;
	}

	hh = h;

	a[0*ntab+0] = ((*func)(x+hh) - (*func)(x-hh)) / (2.0*hh);
	//if (nevals != NULL) *nevals += 2;
	if (nevals != NULL) *nevals = 2;

	terr = 1.0e30;
	if (err != NULL) *err = terr;

	for (i=1;i<ntab;i++) {

		// Successive columns in the Neville tableau will go to smaller stepsizes and higher orders of extrapolation.

		hh /= con; // Try new, smaller step size

		a[i*ntab+0] = ((*func)(x+hh) - (*func)(x-hh)) / (2.0*hh);

		if (nevals != NULL) *nevals += 2;

		fac = con2;

		for (j=1;j<=i;j++) {

			// Compute extrapolations of various orders, requiring no new function evaluations.
			a[i*ntab+j] = (a[i*ntab+j-1]*fac - a[(i-1)*ntab+j-1]) / (fac - 1.0);

			fac *= con2;

			errt = MAX( fabs( a[i*ntab+j] - a[i*ntab+j-1] ), fabs( a[i*ntab+j] - a[(i-1)*ntab+j-1] ) );

			// The error strategy is to compare each new extrapolation to one order lower, both at the present stepsize and the previous one.
			if (errt <= terr) {
				// If error is decreased, save the improved answer.
				terr = errt;
				result = a[i*ntab+j];
			}
		}

		// If higher order is worse by a significant factor SAFE, then quit early.
		if (fabs( a[i*ntab+i] - a[(i-1)*ntab+i-1] ) >= safe * terr)
			break;
	}

	if (err != NULL) *err = terr;

	return true;
}




/*****************************************************************/



// Already defined in san_tools.h
//#define MIN(x,y) ( (x) < (y) ? (x) : (y) )
//#define MAX(x,y) ((x)>(y)?(x):(y))

#define SIGN( a, b ) ((b) >= 0.0 ? fabs(a) : -fabs(a))


/* 
 * svdcomp - SVD decomposition routine. 
 * Takes an mxn matrix a and decomposes it into udv, where u,v are
 * left and right orthogonal transformation matrices, and d is a 
 * diagonal matrix of singular values.
 *
 * This routine is adapted from svdecomp.c in XLISP-STAT 2.1 which is 
 * code from Numerical Recipes adapted by Luke Tierney and David Betz.
 *
 * Input to dsvd is as follows:
 *   a = mxn matrix to be decomposed, gets overwritten with u
 *   m = row dimension of a
 *   n = column dimension of a
 *   w = returns the vector of singular values of a
 *   v = returns the right orthogonal transformation matrix
*/


 
static double PYTHAG(double a, double b) {

	double at = fabs(a), bt = fabs(b), ct, result;

	if (at > bt) {
		ct = bt / at;
		result = at * sqrt(1.0 + ct * ct);
	} else if (bt > 0.0) {
		ct = at / bt;
		result = bt * sqrt(1.0 + ct * ct);
	} else
		result = 0.0;
	return result;
}




/* m - rows, n - cols
   a[ zm ][ zn ] = a[zm*n + zn]; */
bool PK_ComputeSVD_Flat( double *a, int m, int n, double *w, double *v ) {

	int flag, i, its, j, jj, k, l = 0, nm = 0;
	double c, f, h, s, x, y, z;
	double anorm = 0.0, g = 0.0, scale = 0.0;
	double *rv1, smallrv1[ 10 ];

  
	if (m < n) {
		pkprintf_err( "\nPK_ComputeSVD_Flat(): Error: #rows must be >= #cols, found %d/%d.\n\n", m, n );
		return false;
	}
  
	if (n > 10) {
		rv1 = (double*)malloc( n*sizeof(double) );
		if (rv1 == NULL) {
			pkprintf_err( "\nPK_ComputeSVD_Flat(): Error: Could not allocate %s of memory.\n\n", FormatBytes( (double)n*sizeof(double) ).c_str() );
			return false;
		}
	} else
		rv1 = smallrv1;

	/* Householder reduction to bidiagonal form */
	for (i = 0; i < n; i++) {

		/* left-hand reduction */
		l = i + 1;
		rv1[ i ] = scale * g;
		g = 0.0;
		s = 0.0;
		scale = 0.0;
		if (i < m) {
			for (k = i; k < m; k++) 
				scale += fabs(a[k*n+i]);
			if (scale) {
				for (k = i; k < m; k++) {
					a[k*n+i] = a[k*n+i]/scale;
					s += a[k*n+i] * a[k*n+i];
				}
				f = a[i*n+i];
				g = -SIGN( sqrt(s), f );
				h = f * g - s;
				a[i*n+i] = f - g;
				if (i != n - 1) {
					for (j = l; j < n; j++) {
						for (s = 0.0, k = i; k < m; k++) 
							s += a[k*n+i] * a[k*n+j];
						f = s / h;
						for (k = i; k < m; k++) 
							a[k*n+j] += f * a[k*n+i];
					}
				}
				for (k = i; k < m; k++) 
					a[k*n+i] = a[k*n+i]*scale;
			}
		}
		w[ i ] = scale * g;
	
		/* right-hand reduction */
		g = 0.0;
		s = 0.0;
		scale = 0.0;
		if (i < m && i != n - 1) {

			for (k = l; k < n; k++) 
				scale += fabs(a[i*n+k]);
			if (scale) {
				for (k = l; k < n; k++) {
					a[i*n+k] = a[i*n+k]/scale;
					s += a[i*n+k] * a[i*n+k];
				}
				f = a[i*n+l];
				g = -SIGN( sqrt(s), f );
				h = f * g - s;
				a[i*n+l] = f - g;
				for (k = l; k < n; k++) 
					rv1[ k ] = a[i*n+k] / h;
				if (i != m - 1) {
					for (j = l; j < m; j++) {
						for (s = 0.0, k = l; k < n; k++) 
							s += a[j*n+k] * a[i*n+k];
						for (k = l; k < n; k++) 
							a[j*n+k] += s * rv1[ k ];
					}
				}
				for (k = l; k < n; k++) 
					a[i*n+k] = a[i*n+k]*scale;
			}
		}
		anorm = MAX( anorm, (fabs(w[ i ]) + fabs(rv1[ i ])) );
	}
  
	/* accumulate the right-hand transformation */
	for (i = n - 1; i >= 0; i--) {
		if (i < n - 1) {
			if (g) {
				for (j = l; j < n; j++)
					v[j*n+i] = (a[i*n+j] / a[i*n+l]) / g;
					/* double division to avoid underflow */
				for (j = l; j < n; j++) {
					for (s = 0.0, k = l; k < n; k++) 
						s += a[i*n+k] * v[k*n+j];
					for (k = l; k < n; k++) 
						v[k*n+j] += s * v[k*n+i];
				}
			}
			for (j = l; j < n; j++) 
				v[i*n+j] = v[j*n+i] = 0.0;
		}
		v[i*n+i] = 1.0;
		g = rv1[ i ];
		l = i;
	}
  
	/* accumulate the left-hand transformation */
	for (i = n - 1; i >= 0; i--) {

		l = i + 1;
		g = w[ i ];
		if (i < n - 1) 
			for (j = l; j < n; j++) 
				a[i*n+j] = 0.0;
		if (g) {
			g = 1.0 / g;
			if (i != n - 1) {
				for (j = l; j < n; j++) {
					for (s = 0.0, k = l; k < m; k++) 
						s += a[k*n+i] * a[k*n+j];
					f = (s / a[i*n+i]) * g;
					for (k = i; k < m; k++) 
						a[k*n+j] += f * a[k*n+i];
				}
			}
			for (j = i; j < m; j++) 
				a[j*n+i] = a[j*n+i]*g;
		} else {
			for (j = i; j < m; j++) 
				a[j*n+i] = 0.0;
		}
		++a[i*n+i];
	}

	/* diagonalize the bidiagonal form */
	for (k = n - 1; k >= 0; k--) { /* loop over singular values */

		for (its = 0; its < 30; its++) {   /* loop over allowed iterations */

			flag = 1;
			for (l = k; l >= 0; l--) { /* test for splitting */
				nm = l - 1;
				if (fabs(rv1[ l ]) + anorm == anorm) {
					flag = 0;
					break;
				}
				if (fabs(w[ nm ]) + anorm == anorm) 
					break;
			}
			if (flag) {
				c = 0.0;
				s = 1.0;
				for (i = l; i <= k; i++) {
					f = s * rv1[ i ];
					if (fabs(f) + anorm != anorm) {
						g = w[ i ];
						h = PYTHAG( f, g );
						w[ i ] = h; 
						h = 1.0 / h;
						c = g * h;
						s = (- f * h);
						for (j = 0; j < m; j++) {
							y = a[j*n+nm];
							z = a[j*n+i];
							a[j*n+nm] = y * c + z * s;
							a[j*n+i] = z * c - y * s;
						}
					}
				}
			}
			z = w[ k ];
			if (l == k) {	/* convergence */
				if (z < 0.0) {	 /* make singular value nonnegative */
					w[ k ] = -z;
					for (j = 0; j < n; j++) 
						v[j*n+k] = (-v[j*n+k]);
				}
				break;
			}
			if (its >= 30) {
				if (n > 10)
					free((void*) rv1);
				pkprintf_err( "\nPK_ComputeSVD_Flat(): Error: No convergence after %d iterations.\n\n", its );
				return false;
			}
	
			/* shift from bottom 2 x 2 minor */
			x = w[ l ];
			nm = k - 1;
			y = w[ nm ];
			g = rv1[ nm ];
			h = rv1[ k ];
			f = ((y - z) * (y + z) + (g - h) * (g + h)) / (2.0 * h * y);
			g = PYTHAG( f, 1.0 );
			f = ((x - z) * (x + z) + h * ((y / (f + SIGN( g, f ))) - h)) / x;
		  
			/* next QR transformation */
			c = 1.0;
			s = 1.0;
			for (j = l; j <= nm; j++) {
				i = j + 1;
				g = rv1[ i ];
				y = w[ i ];
				h = s * g;
				g = c * g;
				z = PYTHAG( f, h );
				rv1[ j ] = z;
				c = f / z;
				s = h / z;
				f = x * c + g * s;
				g = g * c - x * s;
				h = y * s;
				y = y * c;
				for (jj = 0; jj < n; jj++) {
					x = v[jj*n+j];
					z = v[jj*n+i];
					v[jj*n+j] = x * c + z * s;
					v[jj*n+i] = z * c - x * s;
				}
				z = PYTHAG( f, h );
				w[ j ] = z;
				if (z) {
					z = 1.0 / z;
					c = f * z;
					s = h * z;
				}
				f = (c * g) + (s * y);
				x = (c * y) - (s * g);
				for (jj = 0; jj < m; jj++) {
					y = a[jj*n+j];
					z = a[jj*n+i];
					a[jj*n+j] = y * c + z * s;
					a[jj*n+i] = z * c - y * s;
				}
			}
			rv1[ l ] = 0.0;
			rv1[ k ] = f;
			w[ k ] = x;
		}
	}

	if (n > 10)
		free( (void*)rv1 );

	return true;
}




bool PK_ComputeSVD( const CPKMatrixMN & input, CPKMatrixMN & out_u, CPKVectorN & out_s, CPKMatrixMN & out_v ) {

	int m, n;
	int z1, z2;
	double *mat_a, *mat_b, *mat_c;


	m = (int)input.GetRows();
	n = (int)input.GetCols();

	//mat_a = new double[m*n];
	//mat_b = new double[ n ];
	//mat_c = new double[n*n];
	PK_NEW_ARRAY( mat_a, double, m*n );
	PK_NEW_ARRAY( mat_b, double, n );
	PK_NEW_ARRAY( mat_c, double, n*n );

	for (z1=0;z1<m;z1++) {
		for (z2=0;z2<n;z2++) {
			if (!CheckFinite( input(z1,z2) )) {
				pkprintf_err( "\nPK_ComputeSVD(): Error: Input matrix has non-finite entries. Not computing SVD.\n\n" );
				delete[  ] mat_a;
				delete[  ] mat_b;
				delete[  ] mat_c;
				return false;
			}
			mat_a[z1*n+z2] = input(z1,z2);
		}
	}

	PK_ComputeSVD_Flat( mat_a, m, n, mat_b, mat_c );

	out_u = CPKMatrixMN( m, n );
	out_s = CPKVectorN( n );
	out_v = CPKMatrixMN( n, n );

	for (z1=0;z1<n;z1++)
		for (z2=0;z2<m;z2++)
			out_u( z2, z1 ) = mat_a[z2*n+z1];

	for (z1=0;z1<n;z1++)
		out_s[ z1 ] = mat_b[ z1 ];

	for (z1=0;z1<n;z1++)
		for (z2=0;z2<n;z2++)
			out_v( z2, z1 ) = mat_c[z2*n+z1];

	delete[  ] mat_a;
	delete[  ] mat_b;
	delete[  ] mat_c;

	return true;
}




CPKMatrixMN PK_ComputePseudoInverse( CPKMatrixMN input ) {

	double *mat_a, *mat_b, *mat_c, tf;
	int z1, z2, z3;
	int m, n;
	CPKMatrixMN mout;


	m = (int)input.GetRows();
	n = (int)input.GetCols();

	//mat_a = new double[m*n];
	//mat_b = new double[ n ];
	//mat_c = new double[n*n];
	PK_NEW_ARRAY( mat_a, double, m*n );
	PK_NEW_ARRAY( mat_b, double, n );
	PK_NEW_ARRAY( mat_c, double, n*n );

	mout = CPKMatrixMN( n, m );

	for (z1=0;z1<m;z1++) {
		for (z2=0;z2<n;z2++) {
			if (!CheckFinite( input(z1,z2) )) {
				pkprintf_err( "\nPK_ComputePseudoInverse(): Error: Input matrix has non-finite entries. Not computing SVD.\n\n" );
				delete[  ] mat_a;
				delete[  ] mat_b;
				delete[  ] mat_c;
				return mout;
			}
			mat_a[z1*n+z2] = input(z1,z2);
		}
	}

	PK_ComputeSVD_Flat( mat_a, m, n, mat_b, mat_c );

	for (z1=0;z1<n;z1++) {
		if (mat_b[ z1 ] != 0) {
			if (fabs(mat_b[ z1 ]) > 1.0E-13)
				mat_b[ z1 ] = 1.0 / mat_b[ z1 ];
			else
				mat_b[ z1 ] = 0;
		}
	}

	for (z1=0;z1<n;z1++) {

		for (z2=0;z2<m;z2++) {

			tf = 0;

			for (z3=0;z3<n;z3++)
				tf += mat_c[z1*n+z3] * mat_b[ z3 ] * mat_a[z2*n+z3];

			mout(z1,z2) = tf;
		}
	}

	delete[  ] mat_a;
	delete[  ] mat_b;
	delete[  ] mat_c;

	return mout;
}




CPKMatrix3 PK_ComputePseudoInverse( CPKMatrix3 input ) {

	double mat_a[ 9 ], mat_b[ 3 ], mat_c[ 9 ], tf;
	int z1, z2, z3;
	CPKMatrix3 mout;


	for (z1=0;z1<3;z1++) {
		for (z2=0;z2<3;z2++) {
			if (!CheckFinite( input(z1,z2) )) {
				pkprintf_err( "\nPK_ComputePseudoInverse(): Error: Input matrix has non-finite entries. Not computing SVD.\n\n" );
				return mout;
			}
			mat_a[z1*3+z2] = input(z1,z2);
		}
	}

	PK_ComputeSVD_Flat( mat_a, 3, 3, mat_b, mat_c );

	for (z1=0;z1<3;z1++) {
		if (mat_b[ z1 ] != 0) {
			if (fabs(mat_b[ z1 ]) > 1.0E-13)
				mat_b[ z1 ] = 1.0 / mat_b[ z1 ];
			else
				mat_b[ z1 ] = 0;
		}
	}

	for (z1=0;z1<3;z1++) {
		for (z2=0;z2<3;z2++) {
			tf = 0;
			for (z3=0;z3<3;z3++)
				tf += mat_c[z1*3+z3] * mat_b[ z3 ] * mat_a[z2*3+z3];
			mout(z1,z2) = tf;
		}
	}

	return mout;
}




CPKVector3 PK_ComputeSingularValues( CPKMatrix3 input ) {

	double mat_a[ 9 ], mat_b[ 3 ], mat_c[ 9 ];
	int z1, z2;

	for (z1=0;z1<3;z1++) {
		for (z2=0;z2<3;z2++) {
			if (!CheckFinite( input(z1,z2) )) {
				pkprintf_err( "\nPK_ComputeSingularValues(): Error: Input matrix has non-finite entries. Not computing SVD.\n\n" );
				return CPKVector3(0,0,0);
			}
			mat_a[z1*3+z2] = input(z1,z2);
		}
	}

	PK_ComputeSVD_Flat( mat_a, 3, 3, mat_b, mat_c );

	return CPKVector3( mat_b[ 0 ], mat_b[ 1 ], mat_b[ 2 ] );
}




void PK_TestPseudoInverse() {

	CPKMatrixMN mat_in, mat_out;
	//double *mat_in, *mat_out;
	int mat_M, z, z2;

	mat_M = 5;

	mat_in = CPKMatrixMN(mat_M,mat_M);
	//mat_out = CPKMatrixMN(mat_M,mat_M);

	for (z=0;z<mat_M;z++) {
//		mat_a[ z ] = new double[mat_M];
//		mat_c[ z ] = new double[mat_M];
		for (z2=0;z2<mat_M;z2++)
			mat_in(z,z2) = ((rand()%20001)-10000)/1000.0;
	}

	pkprintf( "*** Input Matrix:\n" );
	pkprintf( "{ " );
	for (z=0;z<mat_M;z++) {
		pkprintf( "{ " );
		for (z2=0;z2<mat_M;z2++) {
			pkprintf( "%10G", mat_in(z,z2) );
			if (z2 < mat_M-1)
				pkprintf( ", " );
		}
		pkprintf( " }" );
		if (z < mat_M-1)
			pkprintf( ",\n" );
	}
	pkprintf( " }\n\n" );

	mat_out = PK_ComputePseudoInverse( mat_in );

	pkprintf( "*** Moore-Penrose Pseudoinverse:\n" );
	pkprintf( "{ " );
	for (z=0;z<mat_M;z++) {
		pkprintf( "{ " );
		for (z2=0;z2<mat_M;z2++) {
			pkprintf( "%10G", mat_out(z,z2) );
			if (z2 < mat_M-1)
				pkprintf( ", " );
		}
		pkprintf( " }" );
		if (z < mat_M-1)
			pkprintf( ",\n" );
	}
	pkprintf( " }\n\n" );
}



void PK_TestSVD() {

	// SVD-Test

	double *mat_a, *mat_b, *mat_c;
	int mat_M, z, z2;

	mat_M = 5;

	//mat_a = new double[mat_M*mat_M];
	//mat_b = new double[mat_M];
	//mat_c = new double[mat_M*mat_M];
	PK_NEW_ARRAY( mat_a, double, mat_M*mat_M );
	PK_NEW_ARRAY( mat_b, double, mat_M );
	PK_NEW_ARRAY( mat_c, double, mat_M*mat_M );

	for (z=0;z<mat_M;z++) {
//		mat_a[ z ] = new double[mat_M];
//		mat_c[ z ] = new double[mat_M];
		for (z2=0;z2<mat_M;z2++)
			mat_a[z*mat_M+z2] = ((rand()%20001)-10000)/1000.0;
	}

	pkprintf( "*** Input Matrix:\n" );
	pkprintf( "{ " );
	for (z=0;z<mat_M;z++) {
		pkprintf( "{ " );
		for (z2=0;z2<mat_M;z2++) {
			pkprintf( "%10G", mat_a[z*mat_M+z2] );
			if (z2 < mat_M-1)
				pkprintf( ", " );
		}
		pkprintf( " }" );
		if (z < mat_M-1)
			pkprintf( ",\n" );
	}
	pkprintf( " }\n\n" );

	PK_ComputeSVD_Flat( mat_a, mat_M, mat_M, mat_b, mat_c );

	pkprintf( "*** U Matrix:\n" );
	pkprintf( "{ " );
	for (z=0;z<mat_M;z++) {
		pkprintf( "{ " );
		for (z2=0;z2<mat_M;z2++) {
			pkprintf( "%10G", mat_a[z*mat_M+z2] );
			if (z2 < mat_M-1)
				pkprintf( ", " );
		}
		pkprintf( " }" );
		if (z < mat_M-1)
			pkprintf( ",\n" );
	}
	pkprintf( " }\n\n" );

	pkprintf( "*** D Matrix:\n" );
	pkprintf( "{ " );
	for (z=0;z<mat_M;z++) {
		pkprintf( "{ " );
		for (z2=0;z2<mat_M;z2++) {
			if (z == z2)
				pkprintf( "%10G", mat_b[ z ] );
			else
				pkprintf( "%10G", 0.0 );
			if (z2 < mat_M-1)
				pkprintf( ", " );
		}
		pkprintf( " }" );
		if (z < mat_M-1)
			pkprintf( ",\n" );
	}
	pkprintf( " }\n\n" );

	pkprintf( "*** V Matrix:\n" );
	pkprintf( "{ " );
	for (z=0;z<mat_M;z++) {
		pkprintf( "{ " );
		for (z2=0;z2<mat_M;z2++) {
			pkprintf( "%10G", mat_c[z*mat_M+z2] );
			if (z2 < mat_M-1)
				pkprintf( ", " );
		}
		pkprintf( " }" );
		if (z < mat_M-1)
			pkprintf( ",\n" );
	}
	pkprintf( " }\n\n" );
}















/***********************************************************************************
****                                                                            ****
****    Find closest pair of 3D vectors quickly, using 3D divide and conquer    ****
****    with integrated mergesort pruning                                       ****
****                                                                            ****
****    Non-Periodic Case                                                       ****
****                                                                            ****
****    (c) Martin Brehm, 2026                                                  ****
****                                                                            ****
***********************************************************************************/




double CPKClosestPairSolver_Nonperiodic::findClosestPair( const std::vector<CPKVector3> & original_points,
		int *pidx1, int *pidx2 ) {

	const int n = (int)original_points.size();

	if (n < 2)
		return -1.0;

	// 1. Separates Index-Array [0, 1, ..., n-1] anlegen
	std::vector<int> indices( n );
	std::iota( indices.begin(), indices.end(), 0 );

	// 2. Indizes anhand der X-Koordinate der Originalpunkte sortieren
	std::sort( indices.begin(), indices.end(), [ &original_points ]( int a, int b ) {
			return original_points[ a ][ 0 ] < original_points[ b ][ 0 ];
		} );

	// 3. Punkte einmalig synchron zum sortierten Index-Array anordnen,
	// damit alle nachfolgenden Zugriffe sequenziell im CPU-Cache liegen.
	std::vector<CPKVector3> pts( n );
	for (int i=0;i<n;i++)
		pts[ i ] = original_points[ indices[ i ] ];

	// Hilfspuffer fuer das synchrone Mergen und die Grenzstreifen-Pruefung
	std::vector<CPKVector3> temp_pts( n );
	std::vector<int> temp_indices( n );

	double min_dist_sq = 1.0e100;
	int best_id1 = -1;
	int best_id2 = -1;

	// 4. Rekursive Divide-and-Conquer-Suche
	solve( pts, indices, temp_pts, temp_indices, 0, n, min_dist_sq, best_id1, best_id2 );

	if (pidx1 != NULL)
		*pidx1 = best_id1;

	if (pidx2 != NULL)
		*pidx2 = best_id2;

	return sqrt( min_dist_sq );
}




void CPKClosestPairSolver_Nonperiodic::solve( std::vector<CPKVector3> & pts, std::vector<int> & indices,
		std::vector<CPKVector3> & temp_pts, std::vector<int> & temp_indices, int left, int right,
		double & min_dist_sq, int & best_id1, int & best_id2 ) {
		
	const int count = right - left;

	// Base-Case fuer kleine Teilmengen
	if (count <= BASE_CASE_CUTOFF) {
		for (int i=left;i<right;i++) {
			for (int j=i+1;j<right;j++) {
				const double dx = pts[ j ][ 0 ] - pts[ i ][ 0 ];
				if (dx * dx >= min_dist_sq)
					break;
				const double d2 = (pts[ i ] - pts[ j ]).GetLengthSqr();
				if (d2 < min_dist_sq) {
					min_dist_sq = d2;
					best_id1 = indices[ i ];
					best_id2 = indices[ j ];
				}
			}
		}

		// Synchroner Insertion-Sort nach Y fuer Punkte UND Indizes
		// (Bei <= 32 Elementen schneller als std::sort)
		for (int i=left+1;i<right;i++) {
			const CPKVector3 key_pt = pts[ i ];
			const int key_idx = indices[ i ];
			int j = i - 1;
			while ((j >= left) && (pts[ j ][ 1 ] > key_pt[ 1 ])) {
				pts[ j+1 ] = pts[ j ];
				indices[ j+1 ] = indices[ j ];
				j--;
			}
			pts[ j+1 ] = key_pt;
			indices[ j+1 ] = key_idx;
		}
		return;
	}

	const int mid = left + count / 2;
	const double mid_x = pts[ mid ][ 0 ];

	solve( pts, indices, temp_pts, temp_indices, left, mid,  min_dist_sq, best_id1, best_id2 );
	solve( pts, indices, temp_pts, temp_indices, mid, right, min_dist_sq, best_id1, best_id2 );

	// Synchrones Merge beider Haelften nach der Y-Koordinate
	int i = left;
	int j = mid;
	int k = left;
	while ((i < mid) && (j < right)) {
		if (pts[ i ][ 1 ] < pts[ j ][ 1 ]) {
			temp_pts[ k ] = pts[ i ];
			temp_indices[ k ] = indices[ i ];
			i++;
		} else {
			temp_pts[ k ] = pts[ j ];
			temp_indices[ k ] = indices[ j ];
			j++;
		}
		k++;
	}
	while (i < mid) {
		temp_pts[ k ] = pts[ i ];
		temp_indices[ k ] = indices[ i ];
		i++;
		k++;
	}
	while (j < right) {
		temp_pts[ k ] = pts[ j ];
		temp_indices[ k ] = indices[ j ];
		j++;
		k++;
	}

	// Zurueckkopieren und gleichzeitig den Grenzstreifen (Strip) aufbauen
	int strip_size = 0;
	for (int idx=left;idx<right;idx++) {
		pts[ idx ] = temp_pts[ idx ];
		indices[ idx ] = temp_indices[ idx ];
		const double dx = pts[ idx ][ 0 ] - mid_x;
		if (dx * dx < min_dist_sq) {
			temp_pts[ left + strip_size ] = pts[ idx ];
			temp_indices[ left + strip_size ] = indices[ idx ];
			strip_size++;
		}
	}

	// Nachbarschaft im Grenzstreifen pruefen
	for (int s1=0;s1<strip_size;s1++) {

		const CPKVector3 & p1 = temp_pts[ left + s1 ];

		for (int s2=s1+1;s2<strip_size;s2++) {

			const CPKVector3 & p2 = temp_pts[ left + s2 ];

			const double dy = p2[ 1 ] - p1[ 1 ];
			if (dy * dy >= min_dist_sq)
				break;

			const double dz = p2[ 2 ] - p1[ 2 ];
			if (dz * dz >= min_dist_sq)
				continue;

			const double dx = p2[ 0 ] - p1[ 0 ];
			const double d2 = dx * dx + dy * dy + dz * dz;

			if (d2 < min_dist_sq) {
				min_dist_sq = d2;
				best_id1 = temp_indices[ left + s1 ];
				best_id2 = temp_indices[ left + s2 ];
			}
		}
	}
}






/***********************************************************************************
****                                                                            ****
****    Find closest pair of 3D vectors quickly, using 3D divide and conquer    ****
****    with integrated mergesort pruning                                       ****
****                                                                            ****
****    Periodic Case                                                           ****
****                                                                            ****
****    (c) Martin Brehm, 2026                                                  ****
****                                                                            ****
***********************************************************************************/




// Schneller O(N log N) Divide-and-Conquer-Algorithmus unter 3D-PBC.

double CPKClosestPairSolver_Periodic::findClosestPair( const std::vector<CPKVector3> & original_points,
		const CPKMatrix3 & cell, int *pidx1, int *pidx2 ) {

	const int n = (int)original_points.size();

	if (n < 2)
		return -1.0;

	// 1. Inverse Zellmatrix H^-1, Zellhoehen und vorskalierte Matrix scaledH berechnen
	CPKMatrix3 invH;
	BoxContext box{};
	setupCellContext( cell, invH, box );

	// 2. Punkte einmalig in skalierte fraktionale Koordinaten u_k in [0, h_k) projizieren
	std::vector<CPKVector3> proj_initial( n );

	for (int i=0;i<n;i++) {

		CPKVector3 p = invH * original_points[ i ];

		// In das Intervall [0, 1) falten (funktioniert auch fuer ungefaltete Punkte)
		p[ 0 ] -= std::floor( p[ 0 ] );
		if ((p[ 0 ] >= 1.0) || (p[ 0 ] < 0.0))
			p[ 0 ] = 0.0;

		p[ 1 ] -= std::floor( p[ 1 ] );
		if ((p[ 1 ] >= 1.0) || (p[ 1 ] < 0.0))
			p[ 1 ] = 0.0;

		p[ 2 ] -= std::floor( p[ 2 ] );
		if ((p[ 2 ] >= 1.0) || (p[ 2 ] < 0.0))
			p[ 2 ] = 0.0;

		proj_initial[ i ] = CPKVector3( p[ 0 ] * box.hx, p[ 1 ] * box.hy, p[ 2 ] * box.hz );
	}

	// 3. Separates Index-Array anlegen und nach x sortieren
	std::vector<int> indices( n );
	std::iota( indices.begin(), indices.end(), 0 );
	std::sort( indices.begin(), indices.end(), [ &proj_initial ]( int a, int b ) {
			return proj_initial[ a ][ 0 ] < proj_initial[ b ][ 0 ];
		} );

	// 4. Projizierte Punkte synchron zum Index-Array anordnen
	std::vector<CPKVector3> pts( n );
	for (int i=0;i<n;i++)
		pts[ i ] = proj_initial[ indices[ i ] ];

	proj_initial.clear();
	proj_initial.shrink_to_fit();

	std::vector<CPKVector3> temp_pts( n );
	std::vector<int> temp_indices( n );

	double min_dist_sq = 1.0e100;
	int best_id1 = -1;
	int best_id2 = -1;

	// 5. Rekursive Divide-and-Conquer-Suche
	solve( pts, indices, temp_pts, temp_indices, 0, n, box, min_dist_sq, best_id1, best_id2 );

	// 6. Periodischer Wrap-Around-Streifen entlang der X-Grenze (ux ~ 0 und ux ~ hx)
	int wrap_strip_size = 0;
	for (int i=0;i<n;i++) {
		const double d_left = pts[ i ][ 0 ];
		const double d_right = box.hx - pts[ i ][ 0 ];
		if ((d_left * d_left < min_dist_sq) || (d_right * d_right < min_dist_sq)) {
			temp_pts[ wrap_strip_size ] = pts[ i ];
			temp_indices[ wrap_strip_size ] = indices[ i ];
			wrap_strip_size++;
		}
	}

	checkStrip( temp_pts, temp_indices, 0, wrap_strip_size, box, min_dist_sq, best_id1, best_id2 );

	if (best_id1 > best_id2)
		std::swap( best_id1, best_id2 );

	if (pidx1 != NULL)
		*pidx1 = best_id1;

	if (pidx2 != NULL)
		*pidx2 = best_id2;

	return sqrt( min_dist_sq );
}




// Simple O(N^2) Brute-Force-Ansatz ueber eine Doppelschleife (als Referenz zur Verifikation).

double CPKClosestPairSolver_Periodic::findClosestPairBruteForce( const std::vector<CPKVector3> & points,
		const CPKMatrix3 & cell, int *pidx1, int *pidx2 ) {

	const int npoints = (int)points.size();

	if (npoints < 2)
		return -1.0;

	CPKMatrix3 invH = cell;

	if (!invH.Invert()) {
		pkprintf_err( "\nCPKClosestPairSolver_Periodic::findClosestPairBruteForce(): Error: The cell matrix is singular.\n\n" );
		PKABORT;
	}

	double min_dist_sq = 1.0e100;
	int best_id1 = -1;
	int best_id2 = -1;

	for (int i=0;i<npoints;i++) {

		for (int j=i+1;j<npoints;j++) {

			CPKVector3 tv = invH * (points[ j ] - points[ i ]);

			const int nx = (int)floor( tv[ 0 ] + 0.5 );
			if (nx != 0)
				tv[ 0 ] -= nx;

			const int ny = (int)floor( tv[ 1 ] + 0.5 );
			if (ny != 0)
				tv[ 1 ] -= ny;

			const int nz = (int)floor( tv[ 2 ] + 0.5 );
			if (nz != 0)
				tv[ 2 ] -= nz;

			const double d2 = (cell * tv).GetLengthSqr();

			if (d2 < min_dist_sq) {
				min_dist_sq = d2;
				best_id1 = i;
				best_id2 = j;
			}
		}
	}

	if (pidx1 != NULL)
		*pidx1 = best_id1;

	if (pidx2 != NULL)
		*pidx2 = best_id2;

	return sqrt( min_dist_sq );
}




void CPKClosestPairSolver_Periodic::setupCellContext( const CPKMatrix3 & H, CPKMatrix3 & invH, BoxContext & box ) {

	invH = H;
	if (!invH.Invert()) {
		pkprintf_err( "\nCPKClosestPairSolver_Periodic::setupCellContext(): Error: The cell matrix is singular.\n\n" );
		PKABORT;
	}

	box.hx = 1.0 / sqrt( invH( 0, 0 ) * invH( 0, 0 ) + invH( 0, 1 ) * invH( 0, 1 ) + invH( 0, 2 ) * invH( 0, 2 ) );
	box.hy = 1.0 / sqrt( invH( 1, 0 ) * invH( 1, 0 ) + invH( 1, 1 ) * invH( 1, 1 ) + invH( 1, 2 ) * invH( 1, 2 ) );
	box.hz = 1.0 / sqrt( invH( 2, 0 ) * invH( 2, 0 ) + invH( 2, 1 ) * invH( 2, 1 ) + invH( 2, 2 ) * invH( 2, 2 ) );

	box.half_hx = 0.5 * box.hx;
	box.half_hy = 0.5 * box.hy;
	box.half_hz = 0.5 * box.hz;

	const double inv_hx = 1.0 / box.hx;
	const double inv_hy = 1.0 / box.hy;
	const double inv_hz = 1.0 / box.hz;

	for (int row = 0; row < 3; ++row) {
		box.scaledH( row, 0 ) = H( row, 0 ) * inv_hx;
		box.scaledH( row, 1 ) = H( row, 1 ) * inv_hy;
		box.scaledH( row, 2 ) = H( row, 2 ) * inv_hz;
	}
}




void CPKClosestPairSolver_Periodic::checkStrip( const std::vector<CPKVector3> & strip_pts,
		const std::vector<int> & strip_indices, int offset, int strip_size, const BoxContext & box,
		double & min_dist_sq, int & best_id1, int & best_id2) {
		
	// A) Direkte Nachbarn entlang uy
	for (int s1=0;s1<strip_size;s1++) {

		const CPKVector3 & p1 = strip_pts[ offset + s1 ];

		for (int s2=s1+1;s2<strip_size;s2++) {

			const CPKVector3 & p2 = strip_pts[ offset + s2 ];

			const double dy = p2[ 1 ] - p1[ 1 ];

			if (dy * dy >= min_dist_sq)
				break;

			double dz = p2[ 2 ] - p1[ 2 ];

			if (dz > box.half_hz)
				dz -= box.hz;
			else if (dz < -box.half_hz)
				dz += box.hz;

			if (dz * dz >= min_dist_sq)
				continue;

			double dx = p2[ 0 ] - p1[ 0 ];

			if (dx > box.half_hx)
				dx -= box.hx;
			else if (dx < -box.half_hx)
				dx += box.hx;

			if (dx * dx >= min_dist_sq)
				continue;

			const double d2 = (box.scaledH * CPKVector3( dx, dy, dz )).GetLengthSqr();

			if (d2 < min_dist_sq) {
				min_dist_sq = d2;
				best_id1 = strip_indices[ offset + s1 ];
				best_id2 = strip_indices[ offset + s2 ];
			}
		}
	}

	// B) Periodischer Wrap-Around entlang uy
	for (int s1=0;s1<strip_size;s1++) {

		const CPKVector3 & p1 = strip_pts[ offset + s1 ];

		if (p1[ 1 ] * p1[ 1 ] >= min_dist_sq)
			break;

		for (int s2=strip_size-1;s2>s1;s2--) {

			const CPKVector3 & p2 = strip_pts[ offset + s2 ];

			const double dy = (p2[ 1 ] - p1[ 1 ]) - box.hy;

			if (dy * dy >= min_dist_sq)
				break;

			double dz = p2[ 2 ] - p1[ 2 ];

			if (dz > box.half_hz)
				dz -= box.hz;
			else if (dz < -box.half_hz)
				dz += box.hz;

			if (dz * dz >= min_dist_sq)
				continue;

			double dx = p2[ 0 ] - p1[ 0 ];

			if (dx > box.half_hx)
				dx -= box.hx;
			else if (dx < -box.half_hx)
				dx += box.hx;

			if (dx * dx >= min_dist_sq)
				continue;

			const double d2 = (box.scaledH * CPKVector3( dx, dy, dz )).GetLengthSqr();

			if (d2 < min_dist_sq) {
				min_dist_sq = d2;
				best_id1 = strip_indices[ offset + s1 ];
				best_id2 = strip_indices[ offset + s2 ];
			}
		}
	}
}




void CPKClosestPairSolver_Periodic::solve( std::vector<CPKVector3> & pts, std::vector<int> & indices,
		std::vector<CPKVector3> & temp_pts, std::vector<int> & temp_indices, int left, int right,
		const BoxContext & box, double & min_dist_sq, int & best_id1, int & best_id2 ) {
		
	const int count = right - left;

	if (count <= BASE_CASE_CUTOFF) {

		for (int i=left;i<right;i++) {

			const CPKVector3 & p1 = pts[ i ];

			for (int j=i+1;j<right;j++) {

				const CPKVector3 & p2 = pts[ j ];

				double dx = p2[ 0 ] - p1[ 0 ];

				if (dx * dx >= min_dist_sq)
					break;

				double dy = p2[ 1 ] - p1[ 1 ];

				if (dy > box.half_hy)
					dy -= box.hy;
				else if (dy < -box.half_hy)
					dy += box.hy;

				if (dy * dy >= min_dist_sq)
					continue;

				double dz = p2[ 2 ] - p1[ 2 ];

				if (dz > box.half_hz)
					dz -= box.hz;
				else if (dz < -box.half_hz)
					dz += box.hz;

				if (dz * dz >= min_dist_sq)
					continue;

				if (dx > box.half_hx)
					dx -= box.hx;

				const double d2 = (box.scaledH * CPKVector3( dx, dy, dz )).GetLengthSqr();

				if (d2 < min_dist_sq) {
					min_dist_sq = d2;
					best_id1 = indices[ i ];
					best_id2 = indices[ j ];
				}
			}
		}

		for (int i=left+1;i<right;i++) {
			const CPKVector3 key_pt = pts[ i ];
			const int key_idx = indices[ i ];
			int j = i-1;
			while ((j >= left) && (pts[j][ 1 ] > key_pt[ 1 ])) {
				pts[ j + 1 ] = pts[ j ];
				indices[ j + 1 ] = indices[ j ];
				j--;
			}
			pts[ j + 1 ] = key_pt;
			indices[ j + 1 ] = key_idx;
		}

		return;
	}

	const int mid = left + count / 2;
	const double mid_ux = pts[ mid ][ 0 ];

	solve( pts, indices, temp_pts, temp_indices, left, mid,  box, min_dist_sq, best_id1, best_id2 );
	solve( pts, indices, temp_pts, temp_indices, mid, right, box, min_dist_sq, best_id1, best_id2 );

	int i = left, j = mid, k = left;

	while ((i < mid) && (j < right)) {
		if (pts[ i ][ 1 ] < pts[ j ][ 1 ]) {
			temp_pts[ k ] = pts[ i ];
			temp_indices[ k ] = indices[ i ];
			i++;
		} else {
			temp_pts[ k ] = pts[ j ];
			temp_indices[ k ] = indices[ j ];
			j++;
		}
		k++;
	}
	while (i < mid) {
		temp_pts[ k ] = pts[ i ];
		temp_indices[ k ] = indices[ i ];
		i++;
		k++;
	}
	while (j < right) {
		temp_pts[ k ] = pts[ j ];
		temp_indices[ k ] = indices[ j ];
		j++;
		k++;
	}

	int strip_size = 0;

	for (int idx=left;idx<right;idx++) {

		pts[ idx ] = temp_pts[ idx ];
		indices[ idx ] = temp_indices[ idx ];

		const double dx = pts[ idx ][ 0 ] - mid_ux;
		if (dx * dx < min_dist_sq) {
			temp_pts[ left + strip_size ] = pts[ idx ];
			temp_indices[ left + strip_size ] = indices[ idx ];
			strip_size++;
		}
	}

	checkStrip( temp_pts, temp_indices, left, strip_size, box, min_dist_sq, best_id1, best_id2 );
}











void PK_TestClosestPairSolvers() {

	pkprintf( "Constructing points...\n" );

	constexpr int NUM_POINTS = 20000;

	int z, z2, i1 = -1, i2 = -1;
	double best, t0;

	std::vector<CPKVector3> points( NUM_POINTS );

	std::mt19937_64 rng(42);
	std::uniform_real_distribution<double> dist( -2000.0, 5000.0 );

	for (int i = 0; i < NUM_POINTS; i++)
		points[i] = CPKVector3( dist(rng), dist(rng), dist(rng) );

	pkprintf( "Done.\n\n" );



	// First the non-periodic case

	pkprintf( "*** First the non-periodic case ***\n\n" );

	pkprintf( "Starting test...\n" );

	t0 = PKGetTime();

	best = 1.0e30;

	for (z=0;z<NUM_POINTS;z++) {
		for (z2=z+1;z2<NUM_POINTS;z2++) {
			const double tf = (points[ z2 ] - points[ z ]).GetLengthSqr();
			if (tf < best) {
				best = tf;
				i1 = z;
				i2 = z2;
			}
		}
	}

	best = sqrt( best );

	pkprintf( "Loop-based: The closest distance is %f, between points %d and %d.\n", best, i1, i2 );
	pkprintf( "Execution took %f seconds.\n\n", PKGetTime()-t0 );


	pkprintf( "Starting test...\n" );

	t0 = PKGetTime();

	best = CPKClosestPairSolver_Nonperiodic::findClosestPair( points, &i1, &i2 );

	pkprintf( "New code: The closest distance is %f, between points %d and %d.\n", best, i1, i2 );
	pkprintf( "Execution took %f seconds.\n\n", PKGetTime()-t0 );




	// Now the periodic case


	pkprintf( "*** Now periodic case ***\n\n" );

	CPKMatrix3 cell(
		1000.0,  150.0,   80.0,
		   0.0,  950.0,  120.0,
		   0.0,    0.0,  900.0
	);

	cell = cell.Transpose();

	CPKMatrix3 cell_inv;
	int n;

	cell_inv = cell;
	cell_inv.Invert();


	pkprintf( "Starting test...\n" );

	t0 = PKGetTime();

	best = 1.0e30;

	for (z=0;z<NUM_POINTS;z++) {
		for (z2=z+1;z2<NUM_POINTS;z2++) {

			CPKVector3 tv = cell_inv * (points[ z2 ] - points[ z ]);

			n = (int)floor( tv[ 0 ] + 0.5 );
			if (n != 0)
				tv[ 0 ] -= n;

			n = (int)floor( tv[ 1 ] + 0.5 );
			if (n != 0)
				tv[ 1 ] -= n;

			n = (int)floor( tv[ 2 ] + 0.5 );
			if (n != 0)
				tv[ 2 ] -= n;

			const double tf = (cell * tv).GetLengthSqr();

			if (tf < best) {
				best = tf;
				i1 = z;
				i2 = z2;
			}
		}
	}

	best = sqrt( best );

	pkprintf( "Loop-based: The closest distance is %f, between points %d and %d.\n", best, i1, i2 );
	pkprintf( "Execution took %f seconds.\n\n", PKGetTime()-t0 );



	pkprintf( "Starting test...\n" );

	t0 = PKGetTime();

	best = CPKClosestPairSolver_Periodic::findClosestPair( points, cell, &i1, &i2 );

	pkprintf( "New code: The closest distance is %f, between points %d and %d.\n", best, i1, i2 );
	pkprintf( "Execution took %f seconds.\n\n", PKGetTime()-t0 );



	pkprintf( "Starting test...\n" );

	t0 = PKGetTime();

	best = CPKClosestPairSolver_Periodic::findClosestPairBruteForce( points, cell, &i1, &i2 );

	pkprintf( "New code (loop based): The closest distance is %f, between points %d and %d.\n", best, i1, i2 );
	pkprintf( "Execution took %f seconds.\n\n", PKGetTime()-t0 );
}









/******************************************************************************
*******************************************************************************
****                                                                       ****
****    Custom Floating Point Type for 16 Bit Floats                       ****
****      (c) Martin Brehm, 2026                                           ****
****                                                                       ****
****    - No arithmetic, just storage and conversion                       ****
****    - Adjustable number of exponent bits and scaling pre-factor 2^k    ****
****    - Implements also the FP32 standard "float" case                   ****
****    - Loop free conversion is fast and vectorization friendly          ****
****                                                                       ****
*******************************************************************************
******************************************************************************/




// Explicitly instanciate all template types we use


// Empty sentinel partial specialization
template <int Id>
struct CPKCustomFloat<-1, Id, -1> {};


// Trick to avoid duplicate instantiation if both types are identical...
constexpr bool isDup2 = std::is_same_v<CPKCustomFloat_ForceDervs, CPKCustomFloat_DescVals>;


template struct CPKCustomFloat<
	CPKCustomFloat_ForceDervs::_p1,
	CPKCustomFloat_ForceDervs::_p2,
	CPKCustomFloat_ForceDervs::_p3
>;


template struct CPKCustomFloat<
	isDup2 ? -1 : CPKCustomFloat_DescVals::_p1,
	isDup2 ? -1 : CPKCustomFloat_DescVals::_p2,
	isDup2 ? -1 : CPKCustomFloat_DescVals::_p3
>;


template struct CPKCustomComplex< CPKCustomFloat_ForceDervs >;






// Suggests optimal <ExpBits, ScaleExp> parameters for a desired [min_abs, max_abs] range,
// printing both the full-precision (all-normal) and subnormal-assisted options.
void PK_Suggest_custom_float16_params( double min_abs, double max_abs, std::ostream & os) {

    if (!std::isfinite(min_abs) || !std::isfinite(max_abs) ||
        !(min_abs > 0.0) || !(max_abs > 0.0) || min_abs > max_abs) {
        os << "Invalid range: require 0 < min_abs <= max_abs < Inf.\n";
        return;
    }

    const int e_min = custom_float_detail::floor_log2_exact(min_abs);

    // Search smallest ExpBits (highest MantBits) for both modes
    int norm_exp_bits = -1, norm_scale = 0, norm_eff_bias = 0;
    int sub_exp_bits  = -1, sub_scale  = 0, sub_eff_bias  = 0;

    for (int eb = 2; eb <= 11; ++eb) {
        const int mant_bits    = 15 - eb;
        const int exp_max      = (1 << eb) - 1;
        const int bias         = (1 << (eb - 1)) - 1;
        const int min_eff_bias = custom_float_detail::min_eff_bias_for(eb);
        const int max_eff_bias = 1023;
        const int e_top        = custom_float_detail::required_top_exp(max_abs, mant_bits);

        const int hi_raw = (exp_max - 1) - e_top;
        const int hi     = (hi_raw < max_eff_bias) ? hi_raw : max_eff_bias;

        // Case 1: Full precision (min_normal <= min_abs)
        if (norm_exp_bits < 0) {
            const int lo_raw = 1 - e_min;
            const int lo     = (lo_raw > min_eff_bias) ? lo_raw : min_eff_bias;
            if (lo <= hi) {
                norm_exp_bits = eb;
                // Center spare exponent headroom evenly on log scale
                norm_eff_bias = lo + (hi - lo) / 2;
                norm_scale    = norm_eff_bias - bias;
            }
        }

        // Case 2: Subnormals allowed (min_subnormal <= min_abs)
        if (sub_exp_bits < 0) {
            const int lo_raw = 1 - mant_bits - e_min;
            const int lo     = (lo_raw > min_eff_bias) ? lo_raw : min_eff_bias;
            if (lo <= hi) {
                sub_exp_bits = eb;
                // Choose largest valid EffBias to push min_normal as low as possible,
                // keeping the maximum number of significant bits at min_abs
                sub_eff_bias = hi;
                sub_scale    = sub_eff_bias - bias;
            }
        }

        if (norm_exp_bits >= 0 && sub_exp_bits >= 0) {
            break;
        }
    }

    const std::ios::fmtflags old_flags = os.flags();
    const std::streamsize    old_prec  = os.precision();

    auto print_candidate = [&](int eb, int scale, int eff_bias) {
        const int    mant_bits = 15 - eb;
        const int    exp_max   = (1 << eb) - 1;
        const double min_sub   = std::ldexp(1.0, 1 - eff_bias - mant_bits);
        const double min_norm  = std::ldexp(1.0, 1 - eff_bias);
        const double max_val   = (2.0 - std::ldexp(1.0, -mant_bits)) *
                                 std::ldexp(1.0, (exp_max - 1) - eff_bias);

        os << "  Recommended : CustomFloat16<" << eb << ", " << scale << "> "
           << "(MantBits=" << mant_bits << ", " << (mant_bits + 1) << "-bit normal significand)\n"
           << "  min_subnormal : " << min_sub  << "\n"
           << "  min_normal    : " << min_norm << "\n"
           << "  max_value     : " << max_val  << "\n";
    };

    os << std::scientific << std::setprecision(6)
       << "Suggested CustomFloat16 parameters for [" << min_abs << ", " << max_abs << "]:\n";

    os << "\n1) Full precision across entire range (min_abs in normal range):\n";
    if (norm_exp_bits < 0) {
        os << "  No valid parameters (range exceeds representable double normal bounds).\n";
    } else {
        print_candidate(norm_exp_bits, norm_scale, norm_eff_bias);
    }

    os << "\n2) Allowing subnormals near min_abs (maximizes normal-range precision):\n";
    if (sub_exp_bits < 0) {
        os << "  No valid parameters (range exceeds representable bounds).\n";
    } else if (norm_exp_bits >= 0 && sub_exp_bits == norm_exp_bits) {
        os << "  Same ExpBits (" << norm_exp_bits
           << ") as Option 1 -- allowing subnormals does not gain an extra mantissa bit.\n";
    } else {
        print_candidate(sub_exp_bits, sub_scale, sub_eff_bias);
        const int mant_bits    = 15 - sub_exp_bits;
        const int bits_at_min  = mant_bits + sub_eff_bias + e_min;
        os << "  Precision at min_abs : ~" << bits_at_min
           << " significant bit(s) (vs. " << (mant_bits + 1) << " for normals)\n";
    }

    os.flags(old_flags);
    os.precision(old_prec);
}





#if 0


	#include <type_traits>
	#include <Eigen/Core>


	// -----------------------------------------------------------------------------
	// Eigen NumTraits specializations
	// -----------------------------------------------------------------------------
	namespace Eigen {

		template <int Bits, int ExpBits, int ScaleExp>
		struct NumTraits<CustomFloat<Bits, ExpBits, ScaleExp>>
			: GenericNumTraits<CustomFloat<Bits, ExpBits, ScaleExp>> {
			typedef CustomFloat<Bits, ExpBits, ScaleExp> Real;
			typedef CustomFloat<Bits, ExpBits, ScaleExp> NonInteger;
			typedef CustomFloat<Bits, ExpBits, ScaleExp> Nested;

			enum {
				IsComplex             = 0,
				IsInteger             = 0,
				IsSigned              = 1,
				RequireInitialization = 0, // Skip zero-fill loop on matrix allocation
				ReadCost              = 1,
				AddCost               = 1,
				MulCost               = 1
			};
		};

		template <typename FloatT>
		struct NumTraits<CustomComplex<FloatT>>
			: GenericNumTraits<CustomComplex<FloatT>> {
			typedef FloatT                Real;
			typedef CustomComplex<FloatT> NonInteger;
			typedef CustomComplex<FloatT> Nested;

			enum {
				IsComplex             = 1,
				IsInteger             = 0,
				IsSigned              = 1,
				RequireInitialization = 0, // Skip zero-fill loop on matrix allocation
				ReadCost              = 2,
				AddCost               = 2,
				MulCost               = 2
			};
		};

	} // namespace Eigen


#endif





void PK_test_custom_float() {

    // 1. Inspect limits for chosen template parameters
    CPKCustomFloat<16, 5, 0>::print_limits();   // Standard IEEE binary16
    CPKCustomFloat<16, 5, 16>::print_limits();  // Shifted down by 2^-16

    // 2. Ask the helper to suggest optimal parameters for a known range
    PK_Suggest_custom_float16_params(1e-8, 1e-1);
    std::cout << "\n";
    PK_Suggest_custom_float16_params(10.0, 35.0);

    // 3. Round-trip verification
    using SmallF16 = CPKCustomFloat<16, 5, 16>;
    const double   in  = 1.2345e-7;
    const SmallF16 enc(in);
    const double   out = static_cast<double>(enc);
    std::cout << "\nin=" << in << " -> out=" << out << "\n";


	pkprintf( "################### SBFD:\n\n" );

	// 1.0E-8 .. 100  (eigentlich 1.0E-7) --> Use CPKCustomFloat<16,5,9>

	//  Recommended : CustomFloat16<5, 9> (MantBits=10, 11-bit normal significand)
	//  min_subnormal : 1.164153e-10
	//  min_normal    : 1.192093e-07
	//  max_value     : 1.279375e+02
	//  Precision at min_abs : ~7 significant bit(s) (vs. 11 for normals)

	PK_Suggest_custom_float16_params( 1.0E-8, 1.0E2 );
	PK_Suggest_custom_float16_params( 1.0E-7, 1.0E2 );

	pkprintf( "################### Descriptors:\n\n" );

	// 1.0E-9 .. 1000  (eigentlich 1.0E-7) --> Use CPKCustomFloat<16,5,6>

	//  Recommended : CustomFloat16<5, 6> (MantBits=10, 11-bit normal significand)
	//  min_subnormal : 9.313226e-10
	//  min_normal    : 9.536743e-07
	//  max_value     : 1.023500e+03
	//  Precision at min_abs : ~1 significant bit(s) (vs. 11 for normals)

	PK_Suggest_custom_float16_params( 1.0E-9, 1.0E3 );
	PK_Suggest_custom_float16_params( 1.0E-7, 1.0E3 );


	#if 0

		// Eigen usage example

		using StorageMat = Eigen::Matrix<ComplexF16, Eigen::Dynamic, Eigen::Dynamic>;

		Eigen::MatrixXcd work = Eigen::MatrixXcd::Random(1000, 1000) * 1e-3;

		// Bulk encode (no temporary matrix allocated)
		StorageMat compressed = work.cast<ComplexF16>();

		// Element access via implicit conversion
		std::complex<double> val = compressed(10, 20);
		compressed(10, 20) = std::complex<double>(1.25e-4, -3.5e-5);

		// Bulk decode back to Eigen::MatrixXcd
		Eigen::MatrixXcd restored = compressed.cast<std::complex<double>>();

		// Also works for sub-blocks without decoding the whole matrix
		Eigen::MatrixXcd patch = compressed.block(0, 0, 64, 64).cast<std::complex<double>>();

	#endif
}






