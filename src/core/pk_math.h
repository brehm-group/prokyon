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


#ifndef INC__PK_MATH_H
#define INC__PK_MATH_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"

#include <math.h>
#include <complex>



// Bound checking in vector / matrix element access.
// Disable for max. speed
#define BOUND_MATVEC


#define Pi (3.1415926535897932385)

#define e_const (2.7182818284590452)

#define Sqr(x)  ((x)*(x))




/************************************************************************
***   CPKVector3 - A three-component double precision vector class   ***
************************************************************************/



class CPKVector3 {
public:

	CPKVector3() {
		m_pData[ 0 ] = 0;
		m_pData[ 1 ] = 0;
		m_pData[ 2 ] = 0;
	}


	~CPKVector3() {
	}
	

	CPKVector3( const CPKVector3 & v ) {
		m_pData[ 0 ] = v.m_pData[ 0 ];
		m_pData[ 1 ] = v.m_pData[ 1 ];
		m_pData[ 2 ] = v.m_pData[ 2 ];
	}


	CPKVector3 & operator = ( const CPKVector3 & v ) {
		m_pData[ 0 ] = v.m_pData[ 0 ];
		m_pData[ 1 ] = v.m_pData[ 1 ];
		m_pData[ 2 ] = v.m_pData[ 2 ];
		return *this;
	}


	explicit CPKVector3( double f ) {
		m_pData[ 0 ] = f;
		m_pData[ 1 ] = f;
		m_pData[ 2 ] = f;
	}


	CPKVector3( double x, double y, double z ) {
		m_pData[ 0 ] = x;
		m_pData[ 1 ] = y;
		m_pData[ 2 ] = z;
	}


	double & GetAt( int i ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 2)) {
				pkprintf_err( "\n&CPKVector3::GetAt(int): Boundary error (%d/3).\n\n", i );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	double & operator [  ] ( int i ) {
		return GetAt( i );
	}


	const double & GetAt( int i ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 2)) {
				pkprintf_err( "\nCPKVector3::GetAt(int): Boundary error (%d/3).\n\n", i );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	const double & operator [  ] ( int i ) const {
		return GetAt( i );
	}


	double & x() {
		return m_pData[ 0 ];
	}


	double x() const {
		return m_pData[ 0 ];
	}


	double & y() {
		return m_pData[ 1 ];
	}


	double y() const {
		return m_pData[ 1 ];
	}


	double & z() {
		return m_pData[ 2 ];
	}


	double z() const {
		return m_pData[ 2 ];
	}


	CPKVector3 operator + ( const CPKVector3 & v ) const {
		return CPKVector3( m_pData[ 0 ]+v.m_pData[ 0 ], m_pData[ 1 ]+v.m_pData[ 1 ], m_pData[ 2 ]+v.m_pData[ 2 ] );
	}


	CPKVector3 operator - ( const CPKVector3 & v ) const {
		return CPKVector3( m_pData[ 0 ]-v.m_pData[ 0 ], m_pData[ 1 ]-v.m_pData[ 1 ], m_pData[ 2 ]-v.m_pData[ 2 ] );
	}


	CPKVector3 operator * ( double f ) const {
		return CPKVector3( m_pData[ 0 ]*f, m_pData[ 1 ]*f, m_pData[ 2 ]*f );
	}


	CPKVector3 operator / ( double f ) const {
		return CPKVector3( m_pData[ 0 ]/f, m_pData[ 1 ]/f, m_pData[ 2 ]/f );
	}


	CPKVector3 operator - () const {
		CPKVector3 v;
		v.m_pData[ 0 ] = -m_pData[ 0 ];
		v.m_pData[ 1 ] = -m_pData[ 1 ];
		v.m_pData[ 2 ] = -m_pData[ 2 ];
		return v;
	}


	void operator += ( const CPKVector3 & v ) {
		m_pData[ 0 ] += v.m_pData[ 0 ];
		m_pData[ 1 ] += v.m_pData[ 1 ];
		m_pData[ 2 ] += v.m_pData[ 2 ];
	}


	void operator -= ( const CPKVector3 & v ) {
		m_pData[ 0 ] -= v.m_pData[ 0 ];
		m_pData[ 1 ] -= v.m_pData[ 1 ];
		m_pData[ 2 ] -= v.m_pData[ 2 ];
	}


	void operator *= ( double f ) {
		m_pData[ 0 ] *= f;
		m_pData[ 1 ] *= f;
		m_pData[ 2 ] *= f;
	}


	void operator /= ( double f ) {
		m_pData[ 0 ] /= f;
		m_pData[ 1 ] /= f;
		m_pData[ 2 ] /= f;
	}


	double GetLength() const {
		return sqrt( m_pData[ 0 ]*m_pData[ 0 ]+m_pData[ 1 ]*m_pData[ 1 ]+m_pData[ 2 ]*m_pData[ 2 ] );
	}


	double GetLengthSqr() const {
		return (m_pData[ 0 ]*m_pData[ 0 ]+m_pData[ 1 ]*m_pData[ 1 ]+m_pData[ 2 ]*m_pData[ 2 ]);
	}


	void Normalize() {
		double l;
		l = GetLength();
		m_pData[ 0 ] /= l;
		m_pData[ 1 ] /= l;
		m_pData[ 2 ] /= l;
	}


	void Chop( double d ) {
		if ((m_pData[ 0 ] != 0) && (fabs(m_pData[ 0 ]) < d))
			m_pData[ 0 ] = 0;
		if ((m_pData[ 1 ] != 0) && (fabs(m_pData[ 1 ]) < d))
			m_pData[ 1 ] = 0;
		if ((m_pData[ 2 ] != 0) && (fabs(m_pData[ 2 ]) < d))
			m_pData[ 2 ] = 0;
	}


	void PointRoot( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 point );

	//void Dump( int width ) const;

	//std::string ToString( int width ) const;


private:
	double m_pData[ 3 ];
};




double Dihedral( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 norm, bool absolute );




inline double Dihedral_Deg( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 norm, bool absolute ) {

	return Dihedral(vec1,vec2,norm,absolute) * 180.0 / Pi;
}



double DihedralSimple( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 vec3, CPKVector3 vec4 );



inline double DihedralSimple_Deg( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 vec3, CPKVector3 vec4 ) {

	return DihedralSimple(vec1,vec2,vec3,vec4) * 180.0 / Pi;
}



inline void Swap( CPKVector3 & vec1, CPKVector3 & vec2 ) {
	CPKVector3 t;
	t = vec1;
	vec1 = vec2;
	vec2 = t;
}



inline CPKVector3 operator * ( double f, const CPKVector3 & v ) {
	return v*f;
}



inline CPKVector3 CrossP( CPKVector3 vec1, CPKVector3 vec2 ) {
	return CPKVector3(
		vec1[ 1 ]*vec2[ 2 ] - vec1[ 2 ]*vec2[ 1 ],
		vec1[ 2 ]*vec2[ 0 ] - vec1[ 0 ]*vec2[ 2 ],
		vec1[ 0 ]*vec2[ 1 ] - vec1[ 1 ]*vec2[ 0 ]
	);
}



inline double DotP( CPKVector3 vec1, CPKVector3 vec2 ) {
	return vec1[ 0 ]*vec2[ 0 ] + vec1[ 1 ]*vec2[ 1 ] + vec1[ 2 ]*vec2[ 2 ];
}



inline double Angle( CPKVector3 vec1, CPKVector3 vec2 ) {
	double t;
	if ((vec1.GetLength() == 0) || (vec2.GetLength() == 0)) {
		pkprintf_err( PK_COL_PINK, "\nAngle(): Warning: Indeterminate angle between ( %f | %f | %f ) and ( %f | %f | %f ).  ",
			vec1[ 0 ], vec1[ 1 ], vec1[ 2 ], vec2[ 0 ], vec2[ 1 ], vec2[ 2 ] );
		abort();
		return 0;
	}
	t = DotP(vec1,vec2) / vec1.GetLength() / vec2.GetLength();
	if (t > 1.0)
		t = 1.0;
	if (t < -1.0)
		t = -1.0;
	return acos( t );
}



inline double Angle_Deg( CPKVector3 vec1, CPKVector3 vec2 ) {
	double t;
	if ((vec1.GetLength() == 0) || (vec2.GetLength() == 0)) {
		pkprintf_err( PK_COL_PINK, "\nAngle_Deg(): Warning: Indeterminate angle between ( %f | %f | %f ) and ( %f | %f | %f ).  ",
			vec1[ 0 ], vec1[ 1 ], vec1[ 2 ], vec2[ 0 ], vec2[ 1 ], vec2[ 2 ] );
		return 0;
	}
	t = DotP(vec1,vec2) / vec1.GetLength() / vec2.GetLength();
	if (t > 1.0)
		t = 1.0;
	if (t < -1.0)
		t = -1.0;
	t = acos( t );
	return fabs( t*180.0 / Pi );
}



inline double VecDist( CPKVector3 vec1, CPKVector3 vec2 ) {
	return sqrt((vec1[ 0 ]-vec2[ 0 ])*(vec1[ 0 ]-vec2[ 0 ]) + (vec1[ 1 ]-vec2[ 1 ])*(vec1[ 1 ]-vec2[ 1 ]) + (vec1[ 2 ]-vec2[ 2 ])*(vec1[ 2 ]-vec2[ 2 ]));
}



inline CPKVector3 Normalize( CPKVector3 vec ) {
	double tf;
	tf = vec.GetLength();
	return CPKVector3( vec[ 0 ]/tf, vec[ 1 ]/tf, vec[ 2 ]/tf );
}



CPKVector3 PointFromRAD( CPKVector3 r1, CPKVector3 r2, CPKVector3 r3, double r, double a, double d );



void PointRootCoefficients( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 point, double & a, double & b );










/************************************************************
***   CPKMatrix3 - A 3x3 double-precision matrix class   ***
************************************************************/

// The matrix is stored in column-major order.
// The indices for element access are (row,column) (in C++) and [row,column] (in SANskript)
//
// (0,0)  (0,1)  (0,2)
// (1,0)  (1,1)  (1,2)
// (2,0)  (2,1)  (2,2)
//
//  (0)    (3)    (6)
//  (1)    (4)    (7)
//  (2)    (5)    (8)


class CPKMatrix3 {
public:

	CPKMatrix3() {
		for (int z=0;z<9;z++)
			m_pData[ z ] = 0;
	}


	~CPKMatrix3() {
	}


	CPKMatrix3( const CPKMatrix3 & m ) {
		for (int z=0;z<9;z++)
			m_pData[ z ] = m.m_pData[ z ];
	}


	explicit CPKMatrix3( double f ) {
		for (int z=0;z<9;z++)
			m_pData[ z ] = f;
	}


	CPKMatrix3( double a, double b, double c, double d, double e, double f, double g, double h, double i ) {
		// This initializes the matrix in "natural reading order", i.e.:
		// ( a b c )
		// ( d e f )
		// ( g h i )
		// This does *not* correspond to the internal column-major storage.
		m_pData[ 0 ] = a;
		m_pData[ 1 ] = d;
		m_pData[ 2 ] = g;
		m_pData[ 3 ] = b;
		m_pData[ 4 ] = e;
		m_pData[ 5 ] = h;
		m_pData[ 6 ] = c;
		m_pData[ 7 ] = f;
		m_pData[ 8 ] = i;
	}


	CPKMatrix3 & operator = ( const CPKMatrix3 & m ) {
		for (int z=0;z<9;z++)
			m_pData[ z ] = m.m_pData[ z ];
		return *this;
	}


	double & GetAt( int i ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 8)) {
				pkprintf_err( "\n&CPKMatrix3::GetAt(int): Boundary error (%d/9).\n\n", i );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	const double & GetAt( int i ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 8)) {
				pkprintf_err( "\nCPKMatrix3::GetAt(int): Boundary error (%d/9).\n\n", i );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	double & GetAt( int i, int j ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 2) || (j < 0) || (j > 2)) {
				pkprintf_err( "\n&CPKMatrix3::GetAt(int,int): Boundary error (%d|%d / 3|3).\n\n", i, j );
				PKABORT;
			}
		#endif
		return m_pData[i+j*3];
	}


	const double & GetAt( int i, int j ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 2) || (j < 0) || (j > 2)) {
				pkprintf_err( "\nCPKMatrix3::GetAt(int,int): Boundary error (%d|%d / 3|3).\n\n", i, j );
				PKABORT;
			}
		#endif
		return m_pData[i+j*3];
	}


	double & operator [  ] ( int i ) {
		return GetAt( i );
	}


	const double & operator [  ] ( int i ) const {
		return GetAt( i );
	}


	double & operator () ( int i, int j ) {
		return GetAt( i, j );
	}


	const double & operator () ( int i, int j ) const {
		return GetAt( i, j );
	}


	void operator *= ( double f ) {
		for (int z=0;z<9;z++)
			m_pData[ z ] *= f;
	}


	void operator /= ( double f ) {
		for (int z=0;z<9;z++)
			m_pData[ z ] /= f;
	}


	CPKMatrix3 operator - () const {
		CPKMatrix3 r;
		for (int z=0;z<9;z++)
			r[ z ] = -m_pData[ z ];
		return r;
	}


	CPKMatrix3 operator * ( const CPKMatrix3 & m ) const {
		return CPKMatrix3(
			GetAt(0,0)*m.GetAt(0,0) + GetAt(0,1)*m.GetAt(1,0) + GetAt(0,2)*m.GetAt(2,0),
			GetAt(0,0)*m.GetAt(0,1) + GetAt(0,1)*m.GetAt(1,1) + GetAt(0,2)*m.GetAt(2,1),
			GetAt(0,0)*m.GetAt(0,2) + GetAt(0,1)*m.GetAt(1,2) + GetAt(0,2)*m.GetAt(2,2),
			GetAt(1,0)*m.GetAt(0,0) + GetAt(1,1)*m.GetAt(1,0) + GetAt(1,2)*m.GetAt(2,0),
			GetAt(1,0)*m.GetAt(0,1) + GetAt(1,1)*m.GetAt(1,1) + GetAt(1,2)*m.GetAt(2,1),
			GetAt(1,0)*m.GetAt(0,2) + GetAt(1,1)*m.GetAt(1,2) + GetAt(1,2)*m.GetAt(2,2),
			GetAt(2,0)*m.GetAt(0,0) + GetAt(2,1)*m.GetAt(1,0) + GetAt(2,2)*m.GetAt(2,0),
			GetAt(2,0)*m.GetAt(0,1) + GetAt(2,1)*m.GetAt(1,1) + GetAt(2,2)*m.GetAt(2,1),
			GetAt(2,0)*m.GetAt(0,2) + GetAt(2,1)*m.GetAt(1,2) + GetAt(2,2)*m.GetAt(2,2)
		);
	}


	CPKVector3 operator * ( const CPKVector3 & v ) const {
		return CPKVector3(
			GetAt(0,0)*v[ 0 ] + GetAt(0,1)*v[ 1 ] + GetAt(0,2)*v[ 2 ],
			GetAt(1,0)*v[ 0 ] + GetAt(1,1)*v[ 1 ] + GetAt(1,2)*v[ 2 ],
			GetAt(2,0)*v[ 0 ] + GetAt(2,1)*v[ 1 ] + GetAt(2,2)*v[ 2 ]);
	}


	CPKMatrix3 operator + ( const CPKMatrix3 & v ) const {
		return CPKMatrix3(
			GetAt(0,0)+v(0,0), GetAt(0,1)+v(0,1), GetAt(0,2)+v(0,2),
			GetAt(1,0)+v(1,0), GetAt(1,1)+v(1,1), GetAt(1,2)+v(1,2),
			GetAt(2,0)+v(2,0), GetAt(2,1)+v(2,1), GetAt(2,2)+v(2,2) );
	}


	CPKMatrix3 operator - ( const CPKMatrix3 & v ) const {
		return CPKMatrix3(
			GetAt(0,0)-v(0,0), GetAt(0,1)-v(0,1), GetAt(0,2)-v(0,2),
			GetAt(1,0)-v(1,0), GetAt(1,1)-v(1,1), GetAt(1,2)-v(1,2),
			GetAt(2,0)-v(2,0), GetAt(2,1)-v(2,1), GetAt(2,2)-v(2,2) );
	}


	void operator += ( const CPKMatrix3 & v ) {
		GetAt(0,0)+=v(0,0); GetAt(1,0)+=v(1,0); GetAt(2,0)+=v(2,0);
		GetAt(0,1)+=v(0,1); GetAt(1,1)+=v(1,1); GetAt(2,1)+=v(2,1);
		GetAt(0,2)+=v(0,2); GetAt(1,2)+=v(1,2); GetAt(2,2)+=v(2,2);
	}


	void operator -= ( const CPKMatrix3 & v ) {
		GetAt(0,0)-=v(0,0); GetAt(1,0)-=v(1,0); GetAt(2,0)-=v(2,0);
		GetAt(0,1)-=v(0,1); GetAt(1,1)-=v(1,1); GetAt(2,1)-=v(2,1);
		GetAt(0,2)-=v(0,2); GetAt(1,2)-=v(1,2); GetAt(2,2)-=v(2,2);
	}


	CPKMatrix3 operator * ( double f ) const {
		return CPKMatrix3(
			m_pData[ 0 ]*f, m_pData[ 3 ]*f, m_pData[ 6 ]*f,
			m_pData[ 1 ]*f, m_pData[ 4 ]*f, m_pData[ 7 ]*f,
			m_pData[ 2 ]*f, m_pData[ 5 ]*f, m_pData[ 8 ]*f );
	}


	CPKMatrix3 operator / ( double f ) const {
		return CPKMatrix3(
			m_pData[ 0 ]/f, m_pData[ 3 ]/f, m_pData[ 6 ]/f,
			m_pData[ 1 ]/f, m_pData[ 4 ]/f, m_pData[ 7 ]/f,
			m_pData[ 2 ]/f, m_pData[ 5 ]/f, m_pData[ 8 ]/f );
	}


	void RotMat( const CPKVector3 & vec, double a ) {
		double ca, sa;
		ca = cos( a );
		sa = sin( a );
		// M*v rotates v by +a around vec (right-handed)
		GetAt( 0, 0 ) = (double)(vec[ 0 ]*vec[ 0 ]*(1.0-ca) + ca);
		GetAt( 1, 0 ) = (double)(vec[ 0 ]*vec[ 1 ]*(1.0-ca) + vec[ 2 ]*sa);
		GetAt( 2, 0 ) = (double)(vec[ 0 ]*vec[ 2 ]*(1.0-ca) - vec[ 1 ]*sa);
		GetAt( 0, 1 ) = (double)(vec[ 1 ]*vec[ 0 ]*(1.0-ca) - vec[ 2 ]*sa);
		GetAt( 1, 1 ) = (double)(vec[ 1 ]*vec[ 1 ]*(1.0-ca) + ca);
		GetAt( 2, 1 ) = (double)(vec[ 1 ]*vec[ 2 ]*(1.0-ca) + vec[ 0 ]*sa);
		GetAt( 0, 2 ) = (double)(vec[ 2 ]*vec[ 0 ]*(1.0-ca) + vec[ 1 ]*sa);
		GetAt( 1, 2 ) = (double)(vec[ 2 ]*vec[ 1 ]*(1.0-ca) - vec[ 0 ]*sa);
		GetAt( 2, 2 ) = (double)(vec[ 2 ]*vec[ 2 ]*(1.0-ca) + ca);
	}


	void ZeroMatrix() { 
		GetAt( 0, 0 ) = 0;
		GetAt( 1, 0 ) = 0;
		GetAt( 2, 0 ) = 0;
		GetAt( 0, 1 ) = 0;
		GetAt( 1, 1 ) = 0;
		GetAt( 2, 1 ) = 0;
		GetAt( 0, 2 ) = 0;
		GetAt( 1, 2 ) = 0;
		GetAt( 2, 2 ) = 0;
	}


	void Unity() { 
		GetAt( 0, 0 ) = 1.0;
		GetAt( 1, 0 ) = 0;
		GetAt( 2, 0 ) = 0;
		GetAt( 0, 1 ) = 0;
		GetAt( 1, 1 ) = 1.0;
		GetAt( 2, 1 ) = 0;
		GetAt( 0, 2 ) = 0;
		GetAt( 1, 2 ) = 0;
		GetAt( 2, 2 ) = 1.0;
	}


	CPKMatrix3 Transpose() const {
		return CPKMatrix3(
			GetAt( 0, 0 ), GetAt( 1, 0 ), GetAt( 2, 0 ),
			GetAt( 0, 1 ), GetAt( 1, 1 ), GetAt( 2, 1 ),
			GetAt( 0, 2 ), GetAt( 1, 2 ), GetAt( 2, 2 )
		);
	}


	double Det() const {
          return
              GetAt( 0, 0 ) * (GetAt( 2, 2 ) * GetAt( 1, 1 ) - GetAt( 2, 1 ) * GetAt( 1, 2 ))
            - GetAt( 1, 0 ) * (GetAt( 2, 2 ) * GetAt( 0, 1 ) - GetAt( 2, 1 ) * GetAt( 0, 2 ))
            + GetAt( 2, 0 ) * (GetAt( 1, 2 ) * GetAt( 0, 1 ) - GetAt( 1, 1 ) * GetAt( 0, 2 ));
	}


	void ExtractOperations( double & scalex, double & scaley, double & angle, double & transx, double & transy ) const {
		transx = GetAt( 0, 2 );
		transy = GetAt( 1, 2 );
		scalex = ((GetAt( 0, 0 )>0)?1.0:-1.0) * sqrt(GetAt( 0, 0 )*GetAt( 0, 0 ) + GetAt( 0, 1 )*GetAt( 0, 1 ));
		scaley = ((GetAt( 1, 1 )>0)?1.0:-1.0) * sqrt(GetAt( 1, 0 )*GetAt( 1, 0 ) + GetAt( 1, 1 )*GetAt( 1, 1 ));
		angle = atan2( -GetAt( 0, 1 ), GetAt( 0, 0 ) );
		if ((scalex < 0) && (scaley < 0)) {
			scalex = -scalex;
			scaley = -scaley;
		}
	}


	double GetMeanScale() const {

		double scalex, scaley;

		scalex = ((GetAt(0,0)>0)?1.0:-1.0) * sqrt(GetAt(0,0)*GetAt(0,0) + GetAt(0,1)*GetAt(0,1));
		scaley = ((GetAt(1,1)>0)?1.0:-1.0) * sqrt(GetAt(1,0)*GetAt(1,0) + GetAt(1,1)*GetAt(1,1));

		return sqrt(scalex*scaley);
	}


	void FromOperations( double scalex, double scaley, double rotate, double transx, double transy ) {

		GetAt( 0, 0 ) =  scalex * cos(rotate);
		GetAt( 0, 1 ) = -scalex * sin(rotate);
		GetAt( 0, 2 ) =  transx;
		GetAt( 1, 0 ) =  scaley * sin(rotate);
		GetAt( 1, 1 ) =  scaley * cos(rotate);
		GetAt( 1, 2 ) =  transy;
		GetAt( 2, 0 ) =  0;
		GetAt( 2, 1 ) =  0;
		GetAt( 2, 2 ) =  1.0;
/*		GetAt(0,0) =  scalex * cos(rotate);
		GetAt(0,1) = -scaley * sin(rotate);
		GetAt(0,2) =  transx - centerx*scalex*cos(rotate) + centery*scaley*sin(rotate);
		GetAt(1,0) =  scalex * sin(rotate);
		GetAt(1,1) =  scaley * cos(rotate);
		GetAt(1,2) =  transy - centery*scaley*cos(rotate) - centerx*scalex*sin(rotate);
		GetAt(2,0) =  0;
		GetAt(2,1) =  0;
		GetAt(2,2) =  1.0;*/
	}


	bool Invert();

	void AlignmentMatrix( const CPKVector3 & vec1, const CPKVector3 & vec2 );

private:
	double m_pData[ 9 ];
};



inline CPKMatrix3 operator * ( double f, const CPKMatrix3 & m ) {
	return m*f;
}



inline CPKMatrix3 TensorProduct( const CPKVector3 & v1, const CPKVector3 & v2 ) {

	CPKMatrix3 m;
	int zr, zc;

	for (zr=0;zr<3;zr++)
		for (zc=0;zc<3;zc++)
			m(zr,zc) = v1[ zr ] * v2[ zc ];

	return m;
}




class CPKQuaternion {
public:

	CPKQuaternion() {
		m_pData[ 0 ] = 0.0;
		m_pData[ 1 ] = 0.0;
		m_pData[ 2 ] = 0.0;
		m_pData[ 3 ] = 0.0;
	}


	~CPKQuaternion() {
	}
	

	CPKQuaternion( const CPKQuaternion & v ) {
		m_pData[ 0 ] = v.m_pData[ 0 ];
		m_pData[ 1 ] = v.m_pData[ 1 ];
		m_pData[ 2 ] = v.m_pData[ 2 ];
		m_pData[ 3 ] = v.m_pData[ 3 ];
	}


	CPKQuaternion & operator = ( const CPKQuaternion & v ) {
		m_pData[ 0 ] = v.m_pData[ 0 ];
		m_pData[ 1 ] = v.m_pData[ 1 ];
		m_pData[ 2 ] = v.m_pData[ 2 ];
		m_pData[ 3 ] = v.m_pData[ 3 ];
		return *this;
	}


	CPKQuaternion( double r, double i, double j, double k ) {
		m_pData[ 0 ] = r;
		m_pData[ 1 ] = i;
		m_pData[ 2 ] = j;
		m_pData[ 3 ] = k;
	}


	double & GetAt( int i ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 3)) {
				pkprintf_err( "\n&CPKQuaternion::GetAt(int): Boundary Error (%d/4).\n\n", i );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	double & operator [  ] ( int i ) {
		return GetAt( i );
	}


	const double & GetAt( int i ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 3)) {
				pkprintf_err( "\nCPKQuaternion::GetAt(int): Boundary Error (%d/4).\n\n", i );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	const double & operator [  ] ( int i ) const {
		return GetAt( i );
	}


	double & r() {
		return m_pData[ 0 ];
	}


	double r() const {
		return m_pData[ 0 ];
	}


	double & i() {
		return m_pData[ 1 ];
	}


	double i() const {
		return m_pData[ 1 ];
	}


	double & j() {
		return m_pData[ 2 ];
	}


	double j() const {
		return m_pData[ 2 ];
	}


	double & k() {
		return m_pData[ 3 ];
	}


	double k() const {
		return m_pData[ 3 ];
	}


	CPKQuaternion operator + ( const CPKQuaternion & v ) const {
		return CPKQuaternion(
			m_pData[ 0 ] + v.m_pData[ 0 ],
			m_pData[ 1 ] + v.m_pData[ 1 ],
			m_pData[ 2 ] + v.m_pData[ 2 ],
			m_pData[ 3 ] + v.m_pData[ 3 ]
		);
	}


	CPKQuaternion operator - ( const CPKQuaternion & v ) const {
		return CPKQuaternion(
			m_pData[ 0 ] - v.m_pData[ 0 ],
			m_pData[ 1 ] - v.m_pData[ 1 ],
			m_pData[ 2 ] - v.m_pData[ 2 ],
			m_pData[ 3 ] - v.m_pData[ 3 ]
		);
	}


	CPKQuaternion operator - () const {
		CPKQuaternion v;
		v.m_pData[ 0 ] = -m_pData[ 0 ];
		v.m_pData[ 1 ] = -m_pData[ 1 ];
		v.m_pData[ 2 ] = -m_pData[ 2 ];
		v.m_pData[ 3 ] = -m_pData[ 3 ];
		return v;
	}


	CPKQuaternion operator * ( const CPKQuaternion & v ) const {
		return CPKQuaternion(
			m_pData[ 0 ]*v.m_pData[ 0 ] - m_pData[ 1 ]*v.m_pData[ 1 ] - m_pData[ 2 ]*v.m_pData[ 2 ] - m_pData[ 3 ]*v.m_pData[ 3 ],
			m_pData[ 0 ]*v.m_pData[ 1 ] + m_pData[ 1 ]*v.m_pData[ 0 ] + m_pData[ 2 ]*v.m_pData[ 3 ] - m_pData[ 3 ]*v.m_pData[ 2 ],
			m_pData[ 0 ]*v.m_pData[ 2 ] - m_pData[ 1 ]*v.m_pData[ 3 ] + m_pData[ 2 ]*v.m_pData[ 0 ] + m_pData[ 3 ]*v.m_pData[ 1 ],
			m_pData[ 0 ]*v.m_pData[ 3 ] + m_pData[ 1 ]*v.m_pData[ 2 ] - m_pData[ 2 ]*v.m_pData[ 1 ] + m_pData[ 3 ]*v.m_pData[ 0 ]
		);
	}


	CPKQuaternion operator * ( double f ) const {
		return CPKQuaternion(
			m_pData[ 0 ]*f,
			m_pData[ 1 ]*f,
			m_pData[ 2 ]*f,
			m_pData[ 3 ]*f
		);
	}


	CPKQuaternion operator / ( double f ) const {
		return CPKQuaternion(
			m_pData[ 0 ] / f,
			m_pData[ 1 ] / f,
			m_pData[ 2 ] / f,
			m_pData[ 3 ] / f
		);
	}


	void operator += ( const CPKQuaternion & v ) {
		m_pData[ 0 ] += v.m_pData[ 0 ];
		m_pData[ 1 ] += v.m_pData[ 1 ];
		m_pData[ 2 ] += v.m_pData[ 2 ];
		m_pData[ 3 ] += v.m_pData[ 3 ];
	}


	void operator -= ( const CPKQuaternion & v ) {
		m_pData[ 0 ] -= v.m_pData[ 0 ];
		m_pData[ 1 ] -= v.m_pData[ 1 ];
		m_pData[ 2 ] -= v.m_pData[ 2 ];
		m_pData[ 3 ] -= v.m_pData[ 3 ];
	}


	void operator *= ( const CPKQuaternion & v ) {
		double t0, t1, t2, t3;
		t0 = m_pData[ 0 ]*v.m_pData[ 0 ] - m_pData[ 1 ]*v.m_pData[ 1 ] - m_pData[ 2 ]*v.m_pData[ 2 ] - m_pData[ 3 ]*v.m_pData[ 3 ];
		t1 = m_pData[ 0 ]*v.m_pData[ 1 ] + m_pData[ 1 ]*v.m_pData[ 0 ] + m_pData[ 2 ]*v.m_pData[ 3 ] - m_pData[ 3 ]*v.m_pData[ 2 ];
		t2 = m_pData[ 0 ]*v.m_pData[ 2 ] - m_pData[ 1 ]*v.m_pData[ 3 ] + m_pData[ 2 ]*v.m_pData[ 0 ] + m_pData[ 3 ]*v.m_pData[ 1 ];
		t3 = m_pData[ 0 ]*v.m_pData[ 3 ] + m_pData[ 1 ]*v.m_pData[ 2 ] - m_pData[ 2 ]*v.m_pData[ 1 ] + m_pData[ 3 ]*v.m_pData[ 0 ];
		m_pData[ 0 ] = t0;
		m_pData[ 1 ] = t1;
		m_pData[ 2 ] = t2;
		m_pData[ 3 ] = t3;
	}


	void operator *= ( double f ) {
		m_pData[ 0 ] *= f;
		m_pData[ 1 ] *= f;
		m_pData[ 2 ] *= f;
		m_pData[ 3 ] *= f;
	}


	void operator /= ( double f ) {
		m_pData[ 0 ] /= f;
		m_pData[ 1 ] /= f;
		m_pData[ 2 ] /= f;
		m_pData[ 3 ] /= f;
	}


	CPKQuaternion Conjugate() const {
		CPKQuaternion v;
		v.m_pData[ 0 ] =  m_pData[ 0 ];
		v.m_pData[ 1 ] = -m_pData[ 1 ];
		v.m_pData[ 2 ] = -m_pData[ 2 ];
		v.m_pData[ 3 ] = -m_pData[ 3 ];
		return v;
	}


	CPKQuaternion Inverse() const {
		CPKQuaternion v;
		double normsq = m_pData[ 0 ]*m_pData[ 0 ] + m_pData[ 1 ]*m_pData[ 1 ] + m_pData[ 2 ]*m_pData[ 2 ] + m_pData[ 3 ]*m_pData[ 3 ];
		v.m_pData[ 0 ] =  m_pData[ 0 ] / normsq;
		v.m_pData[ 1 ] = -m_pData[ 1 ] / normsq;
		v.m_pData[ 2 ] = -m_pData[ 2 ] / normsq;
		v.m_pData[ 3 ] = -m_pData[ 3 ] / normsq;
		return v;
	}


	// http://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
	void set_from_euler_angles( double phi_in, double theta_in, double psi_in ) {

		m_pData[ 0 ] = cos( phi_in/2.0 ) * cos( theta_in/2.0 ) * cos( psi_in/2.0 )
		           + sin( phi_in/2.0 ) * sin( theta_in/2.0 ) * sin( psi_in/2.0 );
						 			 		 			 		 		  
		m_pData[ 1 ] = sin( phi_in/2.0 ) * cos( theta_in/2.0 ) * cos( psi_in/2.0 )
		           - cos( phi_in/2.0 ) * sin( theta_in/2.0 ) * sin( psi_in/2.0 );
						 			 		 			 		 		  
		m_pData[ 2 ] = cos( phi_in/2.0 ) * sin( theta_in/2.0 ) * cos( psi_in/2.0 )
		           + sin( phi_in/2.0 ) * cos( theta_in/2.0 ) * sin( psi_in/2.0 );
						 			 		 			 		 		  
		m_pData[ 3 ] = cos( phi_in/2.0 ) * cos( theta_in/2.0 ) * sin( psi_in/2.0 )
		           - sin( phi_in/2.0 ) * sin( theta_in/2.0 ) * cos( psi_in/2.0 );
	}


	double GetLength() const {
		return sqrt( m_pData[ 0 ]*m_pData[ 0 ] + m_pData[ 1 ]*m_pData[ 1 ] + m_pData[ 2 ]*m_pData[ 2 ] + m_pData[ 3 ]*m_pData[ 3 ] );
	}


	double GetLengthSqr() const {
		return m_pData[ 0 ]*m_pData[ 0 ] + m_pData[ 1 ]*m_pData[ 1 ] + m_pData[ 2 ]*m_pData[ 2 ] + m_pData[ 3 ]*m_pData[ 3 ];
	}


	CPKVector3 GetVector() const {
		return CPKVector3( m_pData[ 1 ], m_pData[ 2 ], m_pData[ 3 ] );
	}


	CPKVector3 RotateVector( const CPKVector3 & v ) const {
		return ((*this) * CPKQuaternion( 0, v[ 0 ], v[ 1 ], v[ 2 ] ) * this->Conjugate()).GetVector();
	}


/*
	friend inline CPKQuaternion operator * ( const CPKQuaternion &q1, const CPKQuaternion &q2 ) {
		return CPKQuaternion(
			q1.m_pData[ 0 ]*q2.m_pData[ 0 ] - q1.m_pData[ 1 ]*q2.m_pData[ 1 ] - q1.m_pData[ 2 ]*q2.m_pData[ 2 ] - q1.m_pData[ 3 ]*q2.m_pData[ 3 ],
			q1.m_pData[ 0 ]*q2.m_pData[ 1 ] + q1.m_pData[ 1 ]*q2.m_pData[ 0 ] + q1.m_pData[ 2 ]*q2.m_pData[ 3 ] - q1.m_pData[ 3 ]*q2.m_pData[ 2 ],
			q1.m_pData[ 0 ]*q2.m_pData[ 2 ] + q1.m_pData[ 2 ]*q2.m_pData[ 0 ] + q1.m_pData[ 3 ]*q2.m_pData[ 1 ] - q1.m_pData[ 1 ]*q2.m_pData[ 3 ],
			q1.m_pData[ 0 ]*q2.m_pData[ 3 ] + q1.m_pData[ 3 ]*q2.m_pData[ 0 ] + q1.m_pData[ 1 ]*q2.m_pData[ 2 ] - q1.m_pData[ 2 ]*q2.m_pData[ 1 ]
		);
	}
*/

protected:
	double m_pData[ 4 ];
};



inline CPKQuaternion operator * ( double f, const CPKQuaternion & q ) {
	return q*f;
}



/********************************************************************
***   CPKVectorN - A N-component double precision matrix class   ***
********************************************************************/


class CPKVectorN {
public:

	CPKVectorN() {
		m_iDim = 0;
		m_pData = NULL;
	}


	~CPKVectorN() {
		if (m_pData != NULL) {
			delete[  ] m_pData;
			m_pData = NULL;
		}
	}


	CPKVectorN( const CPKVectorN & v ) {
		m_iDim = v.m_iDim;
		//m_pData = new double[m_iDim];
		PK_NEW_ARRAY( m_pData, double, m_iDim );
		memcpy( m_pData, v.m_pData, sizeof(double)*m_iDim );
	}


	CPKVectorN & operator = ( const CPKVectorN & v ) {
		if (&v != this) {
			if (m_pData != NULL)
				delete[  ] m_pData;
			m_iDim = v.m_iDim;
			//m_pData = new double[m_iDim];
			PK_NEW_ARRAY( m_pData, double, m_iDim );
			memcpy( m_pData, v.m_pData, sizeof(double)*m_iDim );
		}
		return *this;
	}


	CPKVectorN( PK_INT_TYPE i, double f ) {
		PK_INT_TYPE z;
		if (i <= 0) {
			pkprintf_err( "\nCPKVectorN(int,double): Error: Invalid dimension (" PK_PF_I ").\n\n", i );
			PKABORT;
		}
		m_iDim = i;
		//m_pData = new double[m_iDim];
		PK_NEW_ARRAY( m_pData, double, m_iDim );
		for (z=0;z<m_iDim;z++)
			m_pData[ z ] = f;
	}


	explicit CPKVectorN( PK_INT_TYPE i ) {
		PK_INT_TYPE z;
		if (i <= 0) {
			pkprintf_err( "\nCPKVectorN(int): Error: Invalid dimension (" PK_PF_I ").\n\n", i );
			PKABORT;
		}
		m_iDim = i;
		//m_pData = new double[m_iDim];
		PK_NEW_ARRAY( m_pData, double, m_iDim );
		for (z=0;z<m_iDim;z++)
			m_pData[ z ] = 0;
	}


	void ZeroVector() {
		memset( m_pData, 0, sizeof(double)*m_iDim );
	}


	PK_INT_TYPE GetDim() const {
		return m_iDim;
	}


	double & GetAt( PK_INT_TYPE i ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iDim)) {
				pkprintf_err( "\n&CPKVectorN::GetAt(int): Boundary Error (" PK_PF_I "/" PK_PF_I ").\n\n", i, m_iDim );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	const double & GetAt( PK_INT_TYPE i ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iDim)) {
				pkprintf_err( "\nCPKVectorN::GetAt(int): Boundary Error (" PK_PF_I "/" PK_PF_I ").\n\n", i, m_iDim );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	double & operator [  ] ( PK_INT_TYPE i ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iDim)) {
				pkprintf_err( "\n&CPKVectorN::operator [  ] (int): Boundary Error (" PK_PF_I "/" PK_PF_I ").\n\n", i, m_iDim );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	const double & operator [  ] ( PK_INT_TYPE i ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iDim)) {
				pkprintf_err( "\nCPKVectorN::operator [  ] (int): Boundary Error (" PK_PF_I "/" PK_PF_I ").\n\n", i, m_iDim );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	CPKVectorN operator + ( const CPKVectorN & v ) const {
		if (m_iDim != v.m_iDim) {
			pkprintf_err( "\nCPKVectorN::operator + (CPKVectorN&): Dimension mismatch (" PK_PF_I " vs " PK_PF_I ").\n\n", m_iDim, v.m_iDim );
			PKABORT;
		}
		CPKVectorN r( m_iDim );
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			r.m_pData[ z ] = m_pData[ z ] + v.m_pData[ z ];
		return r;
	}


	CPKVectorN operator - ( const CPKVectorN & v ) const {
		if (m_iDim != v.m_iDim) {
			pkprintf_err( "\nCPKVectorN::operator - (CPKVectorN&): Dimension mismatch (" PK_PF_I " vs " PK_PF_I ").\n\n", m_iDim, v.m_iDim );
			PKABORT;
		}
		CPKVectorN r( m_iDim );
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			r.m_pData[ z ] = m_pData[ z ] - v.m_pData[ z ];
		return r;
	}


	CPKVectorN operator - () const {
		CPKVectorN r( m_iDim );
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			r.m_pData[ z ] = -m_pData[ z ];
		return r;
	}



	CPKVectorN operator * ( double f ) const {
		CPKVectorN r( m_iDim );
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			r.m_pData[ z ] = m_pData[ z ] * f;
		return r;
	}


	CPKVectorN operator / ( double f ) const {
		CPKVectorN r( m_iDim );
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			r.m_pData[ z ] = m_pData[ z ] / f;
		return r;
	}


	void operator += ( const CPKVectorN & v ) {
		if (m_iDim != v.m_iDim) {
			pkprintf_err( "\nCPKVectorN::operator += (CPKVectorN&): Dimension mismatch (" PK_PF_I " vs " PK_PF_I ").\n\n", m_iDim, v.m_iDim );
			PKABORT;
		}
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			m_pData[ z ] += v.m_pData[ z ];
	}


	void operator -= ( const CPKVectorN & v ) {
		if (m_iDim != v.m_iDim) {
			pkprintf_err( "\nCPKVectorN::operator -= (CPKVectorN&): Dimension mismatch (" PK_PF_I " vs " PK_PF_I ").\n\n", m_iDim, v.m_iDim );
			PKABORT;
		}
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			m_pData[ z ] -= v.m_pData[ z ];
	}


	void operator *= ( double f ) {
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			m_pData[ z ] *= f;
	}


	void operator /= ( double f ) {
		PK_INT_TYPE z;
		for (z=0;z<m_iDim;z++)
			m_pData[ z ] /= f;
	}


	double GetLength() const {
		PK_INT_TYPE z;
		double r=0;
		for (z=0;z<m_iDim;z++)
			r += m_pData[ z ]*m_pData[ z ];
		return sqrt( r );
	}


	double GetLengthSqr() const {
		PK_INT_TYPE z;
		double r=0;
		for (z=0;z<m_iDim;z++)
			r += m_pData[ z ]*m_pData[ z ];
		return r;
	}


	void Normalize() {
		PK_INT_TYPE z;
		double l;
		l = GetLength();
		for (z=0;z<m_iDim;z++)
			m_pData[ z ] /= l;
	}


private:
	double *m_pData;
	PK_INT_TYPE m_iDim;
};



inline CPKVectorN operator * ( double f, const CPKVectorN & v ) {
	return v*f;
}



inline double DotP( const CPKVectorN & vec1, const CPKVectorN & vec2 ) {
	if (vec1.GetDim() != vec2.GetDim()) {
		pkprintf_err( "\nDotP(const CPKVectorN &, const CPKVectorN &): Dimension mismatch (" PK_PF_I " vs " PK_PF_I ").\n\n",
			vec1.GetDim(), vec2.GetDim() );
		PKABORT;
	}
	PK_INT_TYPE z;
	double f=0;
	for (z=0;z<vec1.GetDim();z++)
		f += vec1[ z ]*vec2[ z ];
	return f;
}



inline double Angle( const CPKVectorN & vec1, const CPKVectorN & vec2 ) {
	double t;
	t = DotP(vec1,vec2) / vec1.GetLength() / vec2.GetLength();
	if (t > 1.0)
		t = 1.0;
	if (t < -1.0)
		t = -1.0;
	return (double)acos( t );
}



inline double Angle_Deg( const CPKVectorN & vec1, const CPKVectorN & vec2 ) {
	double t;
	t = DotP(vec1,vec2) / vec1.GetLength() / vec2.GetLength();
	if (t > 1.0)
		t = 1.0;
	if (t < -1.0)
		t = -1.0;
	t = (double)acos( t );
	return (double)fabs( t*180.0 / Pi );
}



inline double VecDist( const CPKVectorN & vec1, const CPKVectorN & vec2 ) {
	return (vec1-vec2).GetLength();
}




/***********************************************************************
***   CPKMatrixMN - A MxN-component double precision matrix class   ***
***********************************************************************/

// The matrix is stored in column-major order.
// The indices for element access are (row,column) (in C++) and [row,column] (in SANskript)
//
// (0,0)  (0,1)  (0,2)
// (1,0)  (1,1)  (1,2)
// (2,0)  (2,1)  (2,2)
//
//  (0)    (3)    (6)
//  (1)    (4)    (7)
//  (2)    (5)    (8)


class CPKMatrixMN {
public:

	CPKMatrixMN() {
		m_iRows = 0;
		m_iCols = 0;
		m_pData = NULL;
	}


	~CPKMatrixMN() {
		if (m_pData != NULL) {
			delete[  ] m_pData;
			m_pData = NULL;
		}
	}


	CPKMatrixMN( const CPKMatrixMN & m ) {
		m_iCols = m.m_iCols;
		m_iRows = m.m_iRows;
		//m_pData = new double[m_iRows*m_iCols];
		PK_NEW_ARRAY( m_pData, double, m_iRows*m_iCols );
		memcpy( m_pData, m.m_pData, sizeof(double)*m_iRows*m_iCols );
	}


	CPKMatrixMN & operator = ( const CPKMatrixMN & m ) {
		if (&m != this) {
			if (m_pData != NULL)
				delete[  ] m_pData;
			m_iRows = m.m_iRows;
			m_iCols = m.m_iCols;
			//m_pData = new double[m_iRows*m_iCols];
			PK_NEW_ARRAY( m_pData, double, m_iRows*m_iCols );
			memcpy( m_pData, m.m_pData, sizeof(double)*m_iRows*m_iCols );
		}
		return *this;
	}


	CPKMatrixMN( PK_INT_TYPE m, PK_INT_TYPE n, double f ) {
		PK_INT_TYPE z;
		if ((m <= 0) || (n <= 0)) {
			pkprintf_err( "\nCPKMatrixMN(int,int,double): Error: Invalid dimensions (" PK_PF_I " x " PK_PF_I ").\n\n", m, n );
			PKABORT;
		}
		m_iRows = m;
		m_iCols = n;
		//m_pData = new double[m_iRows*m_iCols];
		PK_NEW_ARRAY( m_pData, double, m_iRows*m_iCols );
		for (z=0;z<m_iRows*m_iCols;z++)
			m_pData[ z ] = f;
	}


	CPKMatrixMN( PK_INT_TYPE m, PK_INT_TYPE n ) {
		PK_INT_TYPE z;
		if ((m <= 0) || (n <= 0)) {
			pkprintf_err( "\nCPKMatrixMN(int,int): Error: Invalid dimensions (" PK_PF_I " x " PK_PF_I ").\n\n", m, n );
			PKABORT;
		}
		m_iRows = m;
		m_iCols = n;
		//m_pData = new double[m_iRows*m_iCols];
		PK_NEW_ARRAY( m_pData, double, m_iRows*m_iCols );
		for (z=0;z<m_iRows*m_iCols;z++)
			m_pData[ z ] = 0;
	}


	double* GetRawPointer() {
		return m_pData;
	}
	

	const double* GetConstRawPointer() const {
		return m_pData;
	}


	void ZeroMatrix() {
		memset( m_pData, 0, sizeof(double)*m_iCols*m_iRows );
	}


	PK_INT_TYPE GetRows() const {
		return m_iRows;
	}


	PK_INT_TYPE GetCols() const {
		return m_iCols;
	}


	double & GetAt( PK_INT_TYPE i ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iRows*m_iCols)) {
				pkprintf_err( "\n&CPKMatrixMN::GetAt(int): Boundary error (" PK_PF_I "/" PK_PF_I ").\n\n", i, m_iRows*m_iCols );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	const double & GetAt( PK_INT_TYPE i ) const {
		#ifdef BOUND_MATVEC
		if ((i < 0) || (i >= m_iRows*m_iCols)) {
			pkprintf_err( "\nCPKMatrixMN::GetAt(int): Boundary error (" PK_PF_I "/" PK_PF_I ").\n\n", i, m_iRows*m_iCols );
			PKABORT;
		}
		#endif
		return m_pData[ i ];
	}


	double & GetAt( PK_INT_TYPE i, PK_INT_TYPE j ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iRows) || (j < 0) || (j >= m_iCols)) {
				pkprintf_err( "\n&CPKMatrixMN::GetAt(int,int): Boundary error (" PK_PF_I "|" PK_PF_I " / " PK_PF_I "|" PK_PF_I ").\n\n", i, j, m_iRows, m_iCols );
				PKABORT;
			}
		#endif
		return m_pData[i*m_iCols+j];
	}


	const double & GetAt( PK_INT_TYPE i, PK_INT_TYPE j ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iRows) || (j < 0) || (j >= m_iCols)) {
				pkprintf_err( "\nCPKMatrixMN::GetAt(int,int): Boundary error (" PK_PF_I "|" PK_PF_I " / " PK_PF_I "|" PK_PF_I ").\n\n", i, j, m_iRows, m_iCols );
				PKABORT;
			}
		#endif
		return m_pData[i*m_iCols+j];
	}


	double & operator [  ] ( PK_INT_TYPE i ) {
		return GetAt( i );
	}


	const double & operator [  ] ( PK_INT_TYPE i ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iRows*m_iCols)) {
				pkprintf_err( "\nCPKMatrixMN::operator [  ] (int): Boundary error (" PK_PF_I "/" PK_PF_I ").\n\n", i, m_iRows*m_iCols );
				PKABORT;
			}
		#endif
		return m_pData[ i ];
	}


	double & operator () ( PK_INT_TYPE i, PK_INT_TYPE j ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iRows) || (j < 0) || (j >= m_iCols)) {
				pkprintf_err( "\n&CPKMatrixMN::operator () (int,int): Boundary error (" PK_PF_I "|" PK_PF_I " / " PK_PF_I "|" PK_PF_I ").\n\n", i, j, m_iRows, m_iCols );
				PKABORT;
			}
		#endif
		return m_pData[i*m_iCols+j];
	}


	const double & operator () ( PK_INT_TYPE i, PK_INT_TYPE j ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i >= m_iRows) || (j < 0) || (j >= m_iCols)) {
				pkprintf_err( "\nCPKMatrixMN::operator () (int,int): Boundary error (" PK_PF_I "|" PK_PF_I " / " PK_PF_I "|" PK_PF_I ").\n\n", i, j, m_iRows, m_iCols );
				PKABORT;
			}
		#endif
		return m_pData[i*m_iCols+j];
	}


	void operator *= ( double f ) {
		PK_INT_TYPE z;
		for (z=0;z<m_iRows*m_iCols;z++)
			m_pData[ z ] *= f;
	}


	void operator /= ( double f ) {
		PK_INT_TYPE z;
		for (z=0;z<m_iRows*m_iCols;z++)
			m_pData[ z ] /= f;
	}


	CPKMatrixMN operator + ( const CPKMatrixMN & m ) const {
		if ((m_iCols != m.m_iCols) || (m_iRows != m.m_iRows)) {
			pkprintf_err( "\n@CPKMatrixMN::operator + (CPKMatrixMN): Dimension mismatch (" PK_PF_I " x " PK_PF_I " vs " PK_PF_I " x " PK_PF_I ").\n\n", m_iCols, m_iRows, m.m_iCols, m.m_iRows );
			PKABORT;
		}
		PK_INT_TYPE z1, z2;
		CPKMatrixMN r = CPKMatrixMN( m_iRows, m_iCols );
		for (z1=0;z1<m_iRows;z1++)
			for (z2=0;z2<m_iCols;z2++)
				r.GetAt(z1,z2) = GetAt(z1,z2) + m.GetAt(z1,z2);
		return r;
	}


	CPKMatrixMN operator - ( const CPKMatrixMN & m ) const {
		if ((m_iCols != m.m_iCols) || (m_iRows != m.m_iRows)) {
			pkprintf_err( "\n@CPKMatrixMN::operator - (CPKMatrixMN): Dimension mismatch (" PK_PF_I " x " PK_PF_I " vs " PK_PF_I " x " PK_PF_I ").\n\n", m_iCols, m_iRows, m.m_iCols, m.m_iRows );
			PKABORT;
		}
		PK_INT_TYPE z1, z2;
		CPKMatrixMN r = CPKMatrixMN( m_iRows, m_iCols );
		for (z1=0;z1<m_iRows;z1++)
			for (z2=0;z2<m_iCols;z2++)
				r.GetAt(z1,z2) = GetAt(z1,z2) - m.GetAt(z1,z2);
		return r;
	}


	CPKMatrixMN operator - () const {
		CPKMatrixMN r( m_iRows, m_iCols );
		PK_INT_TYPE z1, z2;
		for (z1=0;z1<m_iRows;z1++)
			for (z2=0;z2<m_iCols;z2++)
				r.GetAt(z1,z2) = - GetAt(z1,z2);
		return r;
	}


	CPKMatrixMN operator * ( double f ) const {
		PK_INT_TYPE z1, z2;
		CPKMatrixMN r = CPKMatrixMN( m_iRows, m_iCols );
		for (z1=0;z1<m_iRows;z1++)
			for (z2=0;z2<m_iCols;z2++)
				r.GetAt(z1,z2) = GetAt(z1,z2) * f;
		return r;
	}


	CPKMatrixMN operator / ( double f ) const {
		PK_INT_TYPE z1, z2;
		CPKMatrixMN r = CPKMatrixMN( m_iRows, m_iCols );
		for (z1=0;z1<m_iRows;z1++)
			for (z2=0;z2<m_iCols;z2++)
				r.GetAt(z1,z2) = GetAt(z1,z2) / f;
		return r;
	}


	void operator += ( const CPKMatrixMN & m ) {
		if ((m_iCols != m.m_iCols) || (m_iRows != m.m_iRows)) {
			pkprintf_err( "\n@CPKMatrixMN::operator += (CPKMatrixMN): Dimension mismatch (" PK_PF_I " x " PK_PF_I " vs " PK_PF_I " x " PK_PF_I ").\n\n", m_iCols, m_iRows, m.m_iCols, m.m_iRows );
			PKABORT;
		}
		PK_INT_TYPE z;
		for (z=0;z<m_iRows*m_iCols;z++)
			m_pData[ z ] += m.m_pData[ z ];
	}


	void operator -= ( const CPKMatrixMN & m ) {
		if ((m_iCols != m.m_iCols) || (m_iRows != m.m_iRows)) {
			pkprintf_err( "\n@CPKMatrixMN::operator -= (CPKMatrixMN): Dimension mismatch (" PK_PF_I " x " PK_PF_I " vs " PK_PF_I " x " PK_PF_I ").\n\n", m_iCols, m_iRows, m.m_iCols, m.m_iRows );
			PKABORT;
		}
		PK_INT_TYPE z;
		for (z=0;z<m_iRows*m_iCols;z++)
			m_pData[ z ] -= m.m_pData[ z ];
	}


	CPKMatrixMN operator * ( const CPKMatrixMN & m ) const {
		if (m_iCols != m.m_iRows) {
			pkprintf_err( "\n@CPKMatrixMN::operator * (CPKMatrixMN): Dimension mismatch (" PK_PF_I " vs " PK_PF_I ").\n\n", m_iCols, m.m_iRows );
			PKABORT;
		}
		PK_INT_TYPE z1, z2, z3;
		CPKMatrixMN r = CPKMatrixMN( m_iRows, m.m_iCols );
		r.ZeroMatrix();
		for (z1=0;z1<m_iRows;z1++)
			for (z2=0;z2<m.m_iCols;z2++)
				for (z3=0;z3<m_iCols;z3++)
					r.GetAt( z1, z2 ) += GetAt( z1, z3 ) * m.GetAt( z3, z2 );
		return r;
	}


	CPKVectorN operator * ( const CPKVectorN & v ) const {
		if (m_iCols != v.GetDim()) {
			pkprintf_err( "\n@CPKMatrixMN::operator * (CPKVectorN): Dimension mismatch (" PK_PF_I " vs " PK_PF_I ").\n\n", m_iCols, v.GetDim() );
			PKABORT;
		}
		PK_INT_TYPE z1, z3;
		CPKVectorN r = CPKVectorN( v.GetDim() );
		r.ZeroVector();
		for (z1=0;z1<m_iRows;z1++)
			for (z3=0;z3<m_iCols;z3++)
				r.GetAt( z1 ) += GetAt( z1, z3 ) * v.GetAt( z3 );
		return r;
	}


	void Unity() { 
		if (m_iCols != m_iRows) {
			pkprintf_err( "\nCPKMatrixMN::Unity(): Only defined for square matrices (have " PK_PF_I "x" PK_PF_I ").\n\n", m_iRows, m_iCols );
			PKABORT;
		}
		PK_INT_TYPE z;
		ZeroMatrix();
		for (z=0;z<m_iCols;z++)
			GetAt(z,z) = 1.0;
	}


	CPKMatrixMN Transpose() const {
		PK_INT_TYPE z1, z2;
		CPKMatrixMN r=CPKMatrixMN( m_iCols, m_iRows );
		for (z1=0;z1<m_iRows;z1++)
			for (z2=0;z2<m_iCols;z2++)
				r.GetAt(z2,z1) = GetAt(z1,z2);
		return r;
	}


private:
	double *m_pData;
	PK_INT_TYPE m_iCols;
	PK_INT_TYPE m_iRows;
};



CPKMatrixMN TensorProduct( const CPKVectorN & vec1, const CPKVectorN & vec2 );



CPKMatrixMN Transpose( const CPKMatrixMN & m );



inline CPKMatrixMN operator * ( double f, const CPKMatrixMN & m ) {
	return m*f;
}




/*********************************************************************************
***   CPKEllipsoid - A class for computations on generic 3D ellipsoids        ***
***   The member function for point - ellipsoid distance is adapted from       ***
***   www.geometrictools.com/Documentation/DistancePointEllipseEllipsoid.pdf   ***
*********************************************************************************/



class CPKEllipsoid {
public:

	CPKEllipsoid();

	~CPKEllipsoid();

	void Initialize( CPKVector3 va, CPKVector3 vb, CPKVector3 vc, double ra, double rb, double rc );

	void PointRootDistance(
		CPKVector3 point,
		CPKVector3 & root,
		double *distance
	);

private:

	double GetRoot( double r0, double r1, double z0, double z1, double z2, double g );


	CPKVector3 m_vaVectors[ 3 ];

	// Requires m_faExtent[ 0 ] >= m_faExtent[ 1 ] >= m_faExtent[ 2 ] > 0
	double m_faExtent[ 3 ];

	CPKMatrix3 m_mFromOrtho;
	CPKMatrix3 m_mToOrtho;

};




bool Assignment_Solve_Hungarian( const CPKMatrixMN & dist, std::vector<int> & assignment, double & distsum );




/**********************************************************
***   Solve a linear system based on LU decomposition   ***
**********************************************************/


bool SolveLinearLU( const CPKMatrixMN & a, const CPKVectorN & b, CPKVectorN & x );




/**********************************************************
***   QR Factorization   **********************************
**********************************************************/


/* For updating the permuatation vector in (virtual) column swaps. */
void QR_swap_cols( int *p, int i, int j );

/* Backsolving of a trianglular system. */
void QR_back_solve( double **mat, double *rhs, int rows, int cols, double *sol, int *p );

/* Apply a Householder transform to the matrix at a given spot. */
void QR_householder( double **mat, int rows, int cols, int row_pos, int col_pos, double *result );

/* Routine for applying the Householder transform to the matrix and the 
 * right hand side. */
void QR_apply_householder( double **mat, double *rhs, int rows, int cols, double *house, int row_pos, int *p );

/* Get the column with the largest sub-norm starting from i = p[ j ] = row_pos. */
int QR_get_next_col( double **mat, int rows, int cols, int row_pos, int *p );

/* Solve the least squares problem, sol = mat\rhs . */
void QR_least_squares( double **mat, double *rhs, double *sol, int rows, int cols );

/* A simple matrix-vector product routine. */
void QR_mat_vec( double **mat, int rows, int cols, double *vec, double *rhs );

/* Routine for displaying a matrix. */
void QR_display_mat( double **mat, int rows, int cols, int *p );

/* Routine for displaying a vector. */
void QR_display_vec( double *vec, int rows, int *p );

int QR_Test();






bool Derivative_Ridder( double (*func)(double), double x, double h, double & result, double *err=NULL, int *nevals=NULL );




bool PK_ComputeSVD_Flat( double *a, int m, int n, double *w, double *v );

bool PK_ComputeSVD( const CPKMatrixMN & input, CPKMatrixMN & out_u, CPKVectorN & out_s, CPKMatrixMN & out_v );

CPKMatrixMN PK_ComputePseudoInverse( CPKMatrixMN input );

CPKMatrix3 PK_ComputePseudoInverse( CPKMatrix3 input );

CPKVector3 PK_ComputeSingularValues( CPKMatrix3 input );

void PK_TestPseudoInverse();

void PK_TestSVD();












class CPKClosestPairSolver_Nonperiodic {
public:

	static double findClosestPair( const std::vector<CPKVector3> & original_points,
			int *pidx1, int *pidx2 );


private:

	static constexpr int BASE_CASE_CUTOFF = 32;


	static void solve( std::vector<CPKVector3> & pts, std::vector<int> & indices, std::vector<CPKVector3> & temp_pts,
			std::vector<int> & temp_indices, int left, int right, double & min_dist_sq, int & best_id1, int & best_id2 );
};





class CPKClosestPairSolver_Periodic {
public:


	// Schneller O(N log N) Divide-and-Conquer-Algorithmus unter 3D-PBC.
	static double findClosestPair( const std::vector<CPKVector3> & original_points,
			const CPKMatrix3 & cell, int *pidx1, int *pidx2 );


	// Simpler O(N^2) Brute-Force-Ansatz ueber eine Doppelschleife (als Referenz zur Verifikation).
	static double findClosestPairBruteForce( const std::vector<CPKVector3> & points,
			const CPKMatrix3 & cell, int *pidx1, int *pidx2 );


private:

	static constexpr int BASE_CASE_CUTOFF = 32;


	struct BoxContext {
		double hx, hy, hz;
		double half_hx, half_hy, half_hz;
		CPKMatrix3 scaledH;
	};


	static void setupCellContext( const CPKMatrix3 & H, CPKMatrix3 & invH, BoxContext & box );


	static void checkStrip( const std::vector<CPKVector3> & strip_pts, const std::vector<int> & strip_indices,
			int offset, int strip_size, const BoxContext & box, double & min_dist_sq, int & best_id1, int & best_id2 );


	static void solve( std::vector<CPKVector3> & pts, std::vector<int> & indices, std::vector<CPKVector3> & temp_pts,
			std::vector<int> & temp_indices, int left, int right, const BoxContext & box, double & min_dist_sq,
			int & best_id1, int & best_id2 );

};





void PK_TestClosestPairSolvers();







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




#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>




namespace custom_float_detail {


	constexpr double sq( double x ) noexcept {
		return x * x;
	}


	constexpr double pow2_constexpr(int e) noexcept {
		return (e == 0) ? 1.0
			 : (e > 0)  ? ((e % 2 != 0) ? 2.0 * pow2_constexpr( e - 1 )
										: sq( pow2_constexpr( e / 2 ) ))
						: ((e % 2 != 0) ? 0.5 * pow2_constexpr( e + 1 )
										: sq( pow2_constexpr( e / 2 ) ));
	}


	constexpr int min_eff_bias_for( int exp_bits ) noexcept {
		return (((1 << exp_bits) - 1) - 1024 > -970 - (15 - exp_bits))
				   ? (((1 << exp_bits) - 1) - 1024)
				   : (-970 - (15 - exp_bits));
	}


	inline int floor_log2_exact( double x ) noexcept {
		int exp = 0;
		(void)std::frexp( x, &exp );
		return exp - 1;
	}


	inline int required_top_exp( double max_abs, int mant_bits ) noexcept {
		int exp = 0;
		const double f = std::frexp( max_abs, &exp );
		const double max_frac = 1.0 - std::ldexp( 1.0, -(mant_bits + 1) );
		return (f <= max_frac) ? (exp - 1) : exp;
	}


} // namespace custom_float_detail




// Primary template (Bits must be 16, 32, or 64)
template <int Bits, int ExpBits = (Bits == 64 ? 11 : (Bits == 32 ? 8 : 5)), int ScaleExp = 0>
struct CPKCustomFloat {
    static_assert( (Bits == 16) || (Bits == 32) || (Bits == 64), "CPKCustomFloat Bits must be 16, 32, or 64" );
};




// -----------------------------------------------------------------------------
// 16-bit custom floating-point specialization
// -----------------------------------------------------------------------------
template <int ExpBits, int ScaleExp>
struct CPKCustomFloat<16, ExpBits, ScaleExp> {

    static_assert( std::numeric_limits<double>::is_iec559 && (sizeof(double) == 8),
                   "Requires 64-bit IEEE 754 double" );

    static_assert( (ExpBits >= 2) && (ExpBits <= 11),
                   "ExpBits must be in [2, 11] (leaving 4..13 mantissa bits)" );

	static constexpr int _p1 = 16;
    static constexpr int _p2 = ExpBits;
    static constexpr int _p3 = ScaleExp;

    static constexpr int MantBits    = 15 - ExpBits;
    static constexpr int Shift       = 52 - MantBits;
    static constexpr int ExpMax      = (1 << ExpBits) - 1;
    static constexpr int Bias        = (1 << (ExpBits - 1)) - 1;
    static constexpr int MinEffBias  = custom_float_detail::min_eff_bias_for( ExpBits );
    static constexpr int MaxEffBias  = 1023;
    static constexpr int MinScaleExp = MinEffBias - Bias;
    static constexpr int MaxScaleExp = MaxEffBias - Bias;

    static_assert( (ScaleExp >= MinScaleExp) && (ScaleExp <= MaxScaleExp),
                   "ScaleExp pushes format outside valid IEEE 754 double exponent range");

    static constexpr int      EffBias = Bias + ScaleExp;
    static constexpr uint16_t InfBits = static_cast<uint16_t>( ExpMax << MantBits );


    constexpr CPKCustomFloat() noexcept = default;


    static constexpr double min_subnormal() noexcept {
        return custom_float_detail::pow2_constexpr( 1 - EffBias - MantBits );
    }


    static constexpr double min_normal() noexcept {
        return custom_float_detail::pow2_constexpr( 1 - EffBias );
    }


    static constexpr double max_value() noexcept {
        return (2.0 - custom_float_detail::pow2_constexpr( -MantBits )) *
               custom_float_detail::pow2_constexpr( (ExpMax - 1) - EffBias );
    }


    static void print_limits( std::ostream & os = std::cout ) {

        const std::ios::fmtflags old_flags = os.flags();
        const std::streamsize    old_prec  = os.precision();

        os << "CustomFloat<16, " << ExpBits << ", " << ScaleExp << "> "
           << "(MantBits=" << MantBits << ", EffBias=" << EffBias << ")\n"
           << std::scientific << std::setprecision( 6 )
           << "  min_subnormal : " << min_subnormal() << "\n"
           << "  min_normal    : " << min_normal()    << "\n"
           << "  max_value     : " << max_value()     << "\n";

        os.flags( old_flags );
        os.precision( old_prec );
    }


    explicit inline CPKCustomFloat( double v ) noexcept {

        constexpr uint64_t ExpOffset    = static_cast<uint64_t>( 1023 - EffBias ) << 52;
        constexpr uint64_t MinNormalU64 = static_cast<uint64_t>( 1024 - EffBias ) << 52;
        constexpr uint64_t MagicSubU64  = static_cast<uint64_t>( 1076 - EffBias - MantBits ) << 52;
        constexpr uint64_t RoundBase    = (1ULL << (Shift - 1)) - 1ULL;

        constexpr int      UnderflowExp = 1023 - EffBias - MantBits;
        constexpr uint64_t UnderflowU64 =
            (UnderflowExp >= 1)
                ? (static_cast<uint64_t>( UnderflowExp >= 1 ? UnderflowExp : 1 ) << 52)
                : (1ULL << (51 + (UnderflowExp <= 0 ? UnderflowExp : 0)));

        const uint64_t u     = double_to_u64( v );
        const uint16_t sign  = static_cast<uint16_t>( (u >> 48) & 0x8000ULL );
        const uint64_t abs_u = u & 0x7FFFFFFFFFFFFFFFULL;

        const uint64_t shifted  = abs_u - ExpOffset;
        const uint64_t lsb      = (shifted >> Shift) & 1ULL;
        const uint64_t norm_u64 = (shifted + RoundBase + lsb) >> Shift;
        uint16_t       res      = (norm_u64 >= InfBits) ? InfBits : static_cast<uint16_t>( norm_u64 );

        const bool     is_sub  = (abs_u < MinNormalU64);
        const uint64_t sub_in  = (is_sub && abs_u > UnderflowU64) ? abs_u : 0ULL;
        const double   sub_d   = u64_to_double( sub_in ) + u64_to_double( MagicSubU64 );
        const uint16_t sub_res = static_cast<uint16_t>( double_to_u64( sub_d ) );

        res = is_sub ? sub_res : res;
        raw = static_cast<uint16_t>( sign | res );
    }


    explicit inline operator double() const noexcept {

        constexpr uint64_t ExpOffset    = static_cast<uint64_t>( 1023 - EffBias ) << 52;
        constexpr uint64_t SubMagicBits = static_cast<uint64_t>( 1024 - EffBias ) << 52;
        constexpr uint16_t MinNormal    = static_cast<uint16_t>( 1u << MantBits );

        const uint64_t sign   = static_cast<uint64_t>( raw & 0x8000u ) << 48;
        const uint16_t mag    = static_cast<uint16_t>( raw & 0x7FFFu );
        const bool     is_sub = (mag < MinNormal);
        const bool     is_inf = (mag >= InfBits);

        uint64_t bits = (static_cast<uint64_t>( mag ) << Shift) + ExpOffset;
        bits += is_sub ? (1ULL << 52) : 0ULL;
        bits |= is_inf ? 0x7FF0000000000000ULL : 0ULL;

        const double val = u64_to_double( bits ) - u64_to_double( is_sub ? SubMagicBits : 0ULL );
        return u64_to_double( double_to_u64( val ) | sign );
    }


	// With implicit assignment, it would not become clear that we reduce precision...
	//inline CPKCustomFloat & operator = ( double v ) noexcept {
    //    *this = CPKCustomFloat( v );
    //    return *this;
    //}


	inline void store( double v ) noexcept {
        *this = CPKCustomFloat(v);
    }


	// False for Inf and NaN, which is also what values beyond max_value() become
	inline bool is_finite() const noexcept {
        return (raw & 0x7FFFu) < InfBits;
    }


private:

    static inline uint64_t double_to_u64( double d ) noexcept {
        uint64_t u = 0;
        std::memcpy( &u, &d, sizeof(u) );
        return u;
    }


    static inline double u64_to_double( uint64_t u ) noexcept {
        double d = 0.0;
        std::memcpy( &d, &u, sizeof(d) );
        return d;
    }


	/**************************************************************************/


    uint16_t raw = 0;
};




// -----------------------------------------------------------------------------
// 32-bit standard IEEE 754 float specialization
// -----------------------------------------------------------------------------
template <int ExpBits, int ScaleExp>
struct CPKCustomFloat<32, ExpBits, ScaleExp> {

    static_assert( std::numeric_limits<float>::is_iec559 && (sizeof(float) == 4),
                   "Requires 32-bit IEEE 754 float" );

    static_assert( (ExpBits == 8) && (ScaleExp == 0),
                   "32-bit CustomFloat uses standard IEEE 754 float (ExpBits=8, ScaleExp=0)" );

	static constexpr int _p1 = 32;
    static constexpr int _p2 = ExpBits;
    static constexpr int _p3 = ScaleExp;

    static constexpr int MantBits = 23;
    static constexpr int Bias     = 127;
    static constexpr int EffBias  = 127;


    constexpr CPKCustomFloat() noexcept = default;


    explicit inline CPKCustomFloat( double v ) noexcept
        : val( (float)v ) {
	}


    explicit inline operator double() const noexcept {
        return (double)val;
    }


	// With implicit assignment, it would not become clear that we reduce precision...
	//inline CPKCustomFloat & operator = ( double v ) noexcept {
    //    *this = CPKCustomFloat( v );
    //    return *this;
    //}


	inline void store( double v ) noexcept {
        *this = CPKCustomFloat( v );
    }


	inline bool is_finite() const noexcept {
        return std::isfinite( val );
    }


    static constexpr double min_subnormal() noexcept {
        return (double)std::numeric_limits<float>::denorm_min();
    }


    static constexpr double min_normal() noexcept {
        return (double)std::numeric_limits<float>::min();
    }


    static constexpr double max_value() noexcept {
        return (double)std::numeric_limits<float>::max();
    }


    static void print_limits( std::ostream & os = std::cout ) {

        const std::ios::fmtflags old_flags = os.flags();
        const std::streamsize    old_prec  = os.precision();

        os << "CustomFloat<32> (standard IEEE 754 float, MantBits=23)\n"
           << std::scientific << std::setprecision( 6 )
           << "  min_subnormal : " << min_subnormal() << "\n"
           << "  min_normal    : " << min_normal()    << "\n"
           << "  max_value     : " << max_value()     << "\n";

        os.flags( old_flags );
        os.precision( old_prec );
    }


	/********************************************************/


    float val = 0.0f;
};




// -----------------------------------------------------------------------------
// 64-bit standard IEEE 754 float specialization
// -----------------------------------------------------------------------------
template <int ExpBits, int ScaleExp>
struct CPKCustomFloat<64, ExpBits, ScaleExp> {

    static_assert( std::numeric_limits<double>::is_iec559 && (sizeof(double) == 8),
                   "Requires 64-bit IEEE 754 float");

    static_assert( (ExpBits == 11) && (ScaleExp == 0),
                   "64-bit CustomFloat uses standard IEEE 754 float (ExpBits=11, ScaleExp=0)");

	static constexpr int _p1 = 64;
    static constexpr int _p2 = ExpBits;
    static constexpr int _p3 = ScaleExp;

    static constexpr int MantBits = 52;
    static constexpr int Bias     = 1023;
    static constexpr int EffBias  = 1023;


    constexpr CPKCustomFloat() noexcept = default;


    explicit inline CPKCustomFloat( double v ) noexcept
        : val( v ) {
	}


    explicit inline operator double() const noexcept {
        return val;
    }


	// With implicit assignment, it would not become clear that we reduce precision...
	//inline CPKCustomFloat & operator = ( double v ) noexcept {
    //    *this = CPKCustomFloat( v );
    //    return *this;
    //}


	inline void store( double v ) noexcept {
        *this = CPKCustomFloat( v );
    }


	inline bool is_finite() const noexcept {
        return std::isfinite( val );
    }


    static constexpr double min_subnormal() noexcept {
        return std::numeric_limits<double>::denorm_min();
    }


    static constexpr double min_normal() noexcept {
        return std::numeric_limits<double>::min();
    }


    static constexpr double max_value() noexcept {
        return std::numeric_limits<double>::max();
    }


    static void print_limits( std::ostream & os = std::cout ) {

        const std::ios::fmtflags old_flags = os.flags();
        const std::streamsize    old_prec  = os.precision();

        os << "CustomFloat<64> (standard IEEE 754 double, MantBits=52)\n"
           << std::scientific << std::setprecision( 6 )
           << "  min_subnormal : " << min_subnormal() << "\n"
           << "  min_normal    : " << min_normal()    << "\n"
           << "  max_value     : " << max_value()     << "\n";

        os.flags( old_flags );
        os.precision( old_prec );
    }


	/**********************************************************/


    double val = 0.0;
};




// Layout & triviality checks
static_assert( sizeof(CPKCustomFloat<16>) == 2, "Must be 2 bytes" );
static_assert( sizeof(CPKCustomFloat<16, 5, 16>) == 2, "Must be 2 bytes" );
static_assert( sizeof(CPKCustomFloat<32>) == 4, "Must be 4 bytes" );
static_assert( sizeof(CPKCustomFloat<64>) == 8, "Must be 8 bytes" );
static_assert( std::is_trivially_copyable<CPKCustomFloat<16, 5, 16>>::value, "Must be trivially copyable" );
static_assert( std::is_trivially_copyable<CPKCustomFloat<32>>::value, "Must be trivially copyable" );
static_assert( std::is_trivially_copyable<CPKCustomFloat<64>>::value, "Must be trivially copyable" );






template <typename FloatT>
struct CPKCustomComplex {

    constexpr CPKCustomComplex() noexcept = default;


    constexpr CPKCustomComplex( FloatT r, FloatT i = FloatT() ) noexcept
        : re( r ), im( i ) {
	}


    // Supports Eigen::Matrix::Zero() / setZero() via Scalar(0)
    explicit inline CPKCustomComplex(double r, double i = 0.0) noexcept
        : re( r ), im( i ) {
	}


    // Implicit conversion from std::complex<double>
    inline CPKCustomComplex( const std::complex<double> & z ) noexcept
        : re( z.real() ), im( z.imag() ) {
	}


    // Explicit conversion to std::complex<double>
    explicit inline operator std::complex<double>() const noexcept {
        return std::complex<double>( (double)re, (double)im );
    }


	inline void store( const std::complex<double> & z ) noexcept {
        *this = CPKCustomComplex( z );
    }


    constexpr FloatT real() const noexcept {
		return re;
	}


    constexpr FloatT imag() const noexcept {
		return im;
	}


	/*********************************************************************/


    FloatT re;
    FloatT im;
};




// ADL-discoverable helpers so Eigen's mat.real() / mat.imag() work out of the box
template <typename FloatT>
constexpr FloatT real( const CPKCustomComplex<FloatT> & z ) noexcept {
	return z.re;
}




template <typename FloatT>
constexpr FloatT imag( const CPKCustomComplex<FloatT> & z ) noexcept {
	return z.im;
}




// Optional stream operators for debugging / printing Eigen matrices
template <int Bits, int ExpBits, int ScaleExp>
inline std::ostream & operator << ( std::ostream & os, const CPKCustomFloat<Bits, ExpBits, ScaleExp> & x ) {
    return os << (double)x;
}




template <typename FloatT>
inline std::ostream & operator << ( std::ostream & os, const CPKCustomComplex<FloatT> & z ) {
    return os << static_cast<std::complex<double>>( z );
}




// Layout & triviality checks
using ComplexF16 = CPKCustomComplex<CPKCustomFloat<16, 5, 16>>;
using ComplexF32 = CPKCustomComplex<CPKCustomFloat<32>>;
using ComplexF64 = CPKCustomComplex<CPKCustomFloat<64>>;

static_assert( sizeof(ComplexF16) ==  4, "Must be 4 bytes" );
static_assert( sizeof(ComplexF32) ==  8, "Must be 8 bytes" );
static_assert( sizeof(ComplexF64) == 16, "Must be 16 bytes" );
static_assert( std::is_trivially_copyable<ComplexF16>::value, "Must be trivially copyable" );
static_assert( std::is_trivially_copyable<ComplexF32>::value, "Must be trivially copyable" );
static_assert( std::is_trivially_copyable<ComplexF64>::value, "Must be trivially copyable" );




// Decide which reduced-precision types to use, separatels for force dervs and desc values

#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS

	#if   PK_XFLARE_LOWPREC_FORCE_DERVS == 64
		using CPKCustomFloat_ForceDervs = CPKCustomFloat<64>;
	#elif PK_XFLARE_LOWPREC_FORCE_DERVS == 32
		using CPKCustomFloat_ForceDervs = CPKCustomFloat<32>;
	#elif PK_XFLARE_LOWPREC_FORCE_DERVS == 16
		using CPKCustomFloat_ForceDervs = CPKCustomFloat<16,5,9>;
	#else
		#error Invalid value of PK_XFLARE_LOWPREC_FORCE_DERVS.
	#endif

#else

	using CPKCustomFloat_ForceDervs = CPKCustomFloat<64>;

#endif




#ifdef PK_XFLARE_LOWPREC_DESC_VALS

	#if   PK_XFLARE_LOWPREC_DESC_VALS == 64
		using CPKCustomFloat_DescVals = CPKCustomFloat<64>;
	#elif PK_XFLARE_LOWPREC_DESC_VALS == 32
		using CPKCustomFloat_DescVals = CPKCustomFloat<32>;
	#elif PK_XFLARE_LOWPREC_DESC_VALS == 16
		using CPKCustomFloat_DescVals = CPKCustomFloat<16,5,6>;
	#else
		#error Invalid value of PK_XFLARE_LOWPREC_DESC_VALS.
	#endif

#else

	using CPKCustomFloat_DescVals = CPKCustomFloat<64>;

#endif





// Suggests optimal <ExpBits, ScaleExp> parameters for a desired [min_abs, max_abs] range,
// printing both the full-precision (all-normal) and subnormal-assisted options.
void PK_Suggest_custom_float16_params( double min_abs, double max_abs, std::ostream & os = std::cout );


void PK_test_custom_float();






#endif



