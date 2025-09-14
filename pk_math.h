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


#ifndef __PK_MATH_H
#define __PK_MATH_H

// This file must always be the first include
#include "pk_config.h"

#include "pk_tools.h"

#include <math.h>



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
		m_pData[0] = 0;
		m_pData[1] = 0;
		m_pData[2] = 0;
	}


	~CPKVector3() {
	}
	

	CPKVector3( const CPKVector3 &v ) {
		m_pData[0] = v.m_pData[0];
		m_pData[1] = v.m_pData[1];
		m_pData[2] = v.m_pData[2];
	}


	CPKVector3 & operator = ( const CPKVector3 &v ) {
		m_pData[0] = v.m_pData[0];
		m_pData[1] = v.m_pData[1];
		m_pData[2] = v.m_pData[2];
		return *this;
	}


	explicit CPKVector3( double f ) {
		m_pData[0] = f;
		m_pData[1] = f;
		m_pData[2] = f;
	}


	CPKVector3( double x, double y, double z ) {
		m_pData[0] = x;
		m_pData[1] = y;
		m_pData[2] = z;
	}


	double & GetAt( int i ) {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 2)) {
				pkprintf_err( "\n&CPKVector3::GetAt(int): Boundary error (%d/3).\n\n", i );
				PKABORT;
			}
		#endif
		return m_pData[i];
	}


	double & operator [] ( int i ) {
		return GetAt( i );
	}


	const double & GetAt( int i ) const {
		#ifdef BOUND_MATVEC
			if ((i < 0) || (i > 2)) {
				pkprintf_err( "\nCPKVector3::GetAt(int): Boundary error (%d/3).\n\n", i );
				PKABORT;
			}
		#endif
		return m_pData[i];
	}


	const double & operator [] ( int i ) const {
		return GetAt( i );
	}


	double & x() {
		return m_pData[0];
	}


	double x() const {
		return m_pData[0];
	}


	double & y() {
		return m_pData[1];
	}


	double y() const {
		return m_pData[1];
	}


	double & z() {
		return m_pData[2];
	}


	double z() const {
		return m_pData[2];
	}


	CPKVector3 operator + ( const CPKVector3 &v ) const {
		return CPKVector3( m_pData[0]+v.m_pData[0], m_pData[1]+v.m_pData[1], m_pData[2]+v.m_pData[2] );
	}


	CPKVector3 operator - ( const CPKVector3 &v ) const {
		return CPKVector3( m_pData[0]-v.m_pData[0], m_pData[1]-v.m_pData[1], m_pData[2]-v.m_pData[2] );
	}


	CPKVector3 operator * ( double f ) const {
		return CPKVector3( m_pData[0]*f, m_pData[1]*f, m_pData[2]*f );
	}


	CPKVector3 operator / ( double f ) const {
		return CPKVector3( m_pData[0]/f, m_pData[1]/f, m_pData[2]/f );
	}


	CPKVector3 operator - () const {
		CPKVector3 v;
		v.m_pData[0] = -m_pData[0];
		v.m_pData[1] = -m_pData[1];
		v.m_pData[2] = -m_pData[2];
		return v;
	}


	void operator += ( const CPKVector3 &v ) {
		m_pData[0] += v.m_pData[0];
		m_pData[1] += v.m_pData[1];
		m_pData[2] += v.m_pData[2];
	}


	void operator -= ( const CPKVector3 &v ) {
		m_pData[0] -= v.m_pData[0];
		m_pData[1] -= v.m_pData[1];
		m_pData[2] -= v.m_pData[2];
	}


	void operator *= ( double f ) {
		m_pData[0] *= f;
		m_pData[1] *= f;
		m_pData[2] *= f;
	}


	void operator /= ( double f ) {
		m_pData[0] /= f;
		m_pData[1] /= f;
		m_pData[2] /= f;
	}


	double GetLength() const {
		return sqrt(m_pData[0]*m_pData[0]+m_pData[1]*m_pData[1]+m_pData[2]*m_pData[2]);
	}


	double GetLengthSqr() const {
		return (m_pData[0]*m_pData[0]+m_pData[1]*m_pData[1]+m_pData[2]*m_pData[2]);
	}


	void Normalize() {
		double l;
		l = GetLength();
		m_pData[0] /= l;
		m_pData[1] /= l;
		m_pData[2] /= l;
	}


	void Chop( double d ) {
		if ((m_pData[0] != 0) && (fabs(m_pData[0]) < d))
			m_pData[0] = 0;
		if ((m_pData[1] != 0) && (fabs(m_pData[1]) < d))
			m_pData[1] = 0;
		if ((m_pData[2] != 0) && (fabs(m_pData[2]) < d))
			m_pData[2] = 0;
	}


	void PointRoot( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 point );

	//void Dump( int width ) const;

	//std::string ToString( int width ) const;


private:
	double m_pData[3];
};



double Dihedral( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 norm, bool absolute );



inline double Dihedral_Deg( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 norm, bool absolute ) {

	return Dihedral(vec1,vec2,norm,absolute) * 180.0 / Pi;
}



double DihedralSimple( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 vec3, CPKVector3 vec4 );



inline double DihedralSimple_Deg( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 vec3, CPKVector3 vec4 ) {

	return DihedralSimple(vec1,vec2,vec3,vec4) * 180.0 / Pi;
}



inline void Swap( CPKVector3 &vec1, CPKVector3 &vec2 ) {
	CPKVector3 t;
	t = vec1;
	vec1 = vec2;
	vec2 = t;
}



inline CPKVector3 operator * ( double f, const CPKVector3 &v ) {
	return v*f;
}



inline CPKVector3 CrossP( CPKVector3 vec1, CPKVector3 vec2 ) {
	return CPKVector3(
		vec1[1]*vec2[2] - vec1[2]*vec2[1],
		vec1[2]*vec2[0] - vec1[0]*vec2[2],
		vec1[0]*vec2[1] - vec1[1]*vec2[0]
	);
}



inline double DotP( CPKVector3 vec1, CPKVector3 vec2 ) {
	return vec1[0]*vec2[0] + vec1[1]*vec2[1] + vec1[2]*vec2[2];
}



inline double Angle( CPKVector3 vec1, CPKVector3 vec2 ) {
	double t;
	if ((vec1.GetLength() == 0) || (vec2.GetLength() == 0)) {
		pkprintf_err( PK_COL_PINK, "\nAngle(): Warning: Indeterminate angle between ( %f | %f | %f ) and ( %f | %f | %f ).  ",
			vec1[0], vec1[1], vec1[2], vec2[0], vec2[1], vec2[2] );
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
			vec1[0], vec1[1], vec1[2], vec2[0], vec2[1], vec2[2] );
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
	return sqrt((vec1[0]-vec2[0])*(vec1[0]-vec2[0]) + (vec1[1]-vec2[1])*(vec1[1]-vec2[1]) + (vec1[2]-vec2[2])*(vec1[2]-vec2[2]));
}



inline CPKVector3 Normalize( CPKVector3 vec ) {
	double tf;
	tf = vec.GetLength();
	return CPKVector3( vec[0]/tf, vec[1]/tf, vec[2]/tf );
}



CPKVector3 PointFromRAD( CPKVector3 r1, CPKVector3 r2, CPKVector3 r3, double r, double a, double d );



void PointRootCoefficients( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 point, double &a, double &b );






#endif



