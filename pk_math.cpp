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
#include "pk_config.h"

#include "pk_math.h"


const char *GetRevisionInfo_pk_math( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_math() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



/************************************************************************
***   CPKVector3 - A three-component double precision vector class   ***
************************************************************************/




void CPKVector3::PointRoot( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 point ) {

	double a, b;
	CPKVector3 vn;

	vn = CrossP(vec1,vec2);

	const double & ax = vec1[0];
	const double & ay = vec1[1];
	const double & az = vec1[2];
	const double & bx = vec2[0];
	const double & by = vec2[1];
	const double & bz = vec2[2];
	const double & nx = vn[0];
	const double & ny = vn[1];
	const double & nz = vn[2];
	const double & px = point[0];
	const double & py = point[1];
	const double & pz = point[2];

	a = -((bz*ny*px - by*nz*px - bz*nx*py + bx*nz*py + by*nx*pz - bx*ny*pz)/(-az*by*nx + ay*bz*nx + az*bx*ny - ax*bz*ny - ay*bx*nz + ax*by*nz));
	b = -((az*ny*px - ay*nz*px - az*nx*py + ax*nz*py + ay*nx*pz - ax*ny*pz)/( az*by*nx - ay*bz*nx - az*bx*ny + ax*bz*ny + ay*bx*nz - ax*by*nz));

	*this = vec1*a + vec2*b;
}



double Dihedral( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 norm, bool absolute ) {

	CPKVector3 p1, p2;
	CPKVector3 t1, t2;
	double f;

	p1 = CrossP(norm,vec1);
	p2 = CrossP(norm,p1);
	if ((p1.GetLength() == 0) || (p2.GetLength() == 0)) {
		pkprintf_err( "Error in Dihedral().\n" );
		return -1.0;
	}
	t1.PointRoot(p1,p2,vec1);
	t2.PointRoot(p1,p2,vec2);
	f = Angle(t1,t2);
	if (!absolute) {
		if (fabs(Angle(p1,t2)) > Pi/2.0)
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
	d3 = CrossP(d1,d2);
	d1.Normalize();
	d2 = d2 - DotP(d2,d1)*d1;
	d2.Normalize();
	d3.Normalize();
	res = r1 + r * ( (double)cos(a) * d1 + (double)(sin(a) * cos(d)) * d2 + (double)(sin(a) * sin(d)) * d3);

	return res;
}



void PointRootCoefficients( CPKVector3 vec1, CPKVector3 vec2, CPKVector3 point, double &a, double &b ) {

	CPKVector3 vn;

	vn = CrossP(vec1,vec2);

	const double & ax = vec1[0];
	const double & ay = vec1[1];
	const double & az = vec1[2];
	const double & bx = vec2[0];
	const double & by = vec2[1];
	const double & bz = vec2[2];
	const double & nx = vn[0];
	const double & ny = vn[1];
	const double & nz = vn[2];
	const double & px = point[0];
	const double & py = point[1];
	const double & pz = point[2];

	a = -((bz*ny*px - by*nz*px - bz*nx*py + bx*nz*py + by*nx*pz - bx*ny*pz)/(-az*by*nx + ay*bz*nx + az*bx*ny - ax*bz*ny - ay*bx*nz + ax*by*nz));
	b = -((az*ny*px - ay*nz*px - az*nx*py + ax*nz*py + ay*nx*pz - ax*ny*pz)/( az*by*nx - ay*bz*nx - az*bx*ny + ax*bz*ny + ay*bx*nz - ax*by*nz));
}














