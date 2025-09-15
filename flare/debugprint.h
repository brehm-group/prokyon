

#include <stdio.h>
#include "../contrib/Eigen/Dense"
#include "../pk_tools.h"
#include <vector>
#include <string>
#include "../pk_linalg.h"
//#include "histogram2d.h"



#define MEM_LIMIT 51200



inline void PlotMatrix( const CPKMatrixD & mat, const char *s ) {

    UNUSED(mat); UNUSED(s);

/*    CSANHistogram2D histo;
    int zr, zc, zr2, zc2, ir, ic;
    double tf, tf2, minval, logminval;
    int bsx, bsy;
    int psx, psy, ppi;

    pkprintf( "### PlotMatrix\n" );

    if (mat.cols() > 500)
        bsx = (int)ceil(mat.cols()/500.0);
    else
        bsx = 1;

    if (mat.rows() > 500)
        bsy = (int)ceil(mat.rows()/500.0);
    else
        bsy = 1;

    psx = mat.cols() / bsx;
    psy = mat.rows() / bsy;

    histo.m_iResX = psx;
    histo.m_iResY = psy;
    histo.m_fMinValX = 1;
    histo.m_fMaxValX = mat.cols();
    histo.m_fMinValY = 1;
    histo.m_fMaxValY = mat.rows();
    histo.m_fAspectRatio = (double)mat.cols()/mat.rows();
    histo.Create();

    ppi = (int)sqrt( 4.0e6 * histo.m_fAspectRatio );

    pkprintf( "Matrix size %d x %d\n", mat.cols(), mat.rows () );
    pkprintf( "Block size %d x %d\n", bsx, bsy );
    pkprintf( "Plot size %d x %d\n", psx, psy );
    pkprintf( "Plot pixels: %d\n", ppi );


    histo.m_bPixel = true;
    histo.m_fPlotExp = 1.0;
    histo.m_bContourLines = false;
    histo.m_iPlotPixel = ppi;
    histo.m_bDrawMesh = false;
    histo.m_bAxisTicks = false;

    minval = 1.0e30;

    for (zr=0;zr<mat.rows();zr++) {
        for (zc=0;zc<mat.cols();zc++) {
            tf = fabs(mat(zr,zc));
            if ((tf < minval) && (tf >= 1.0e-10))
                minval = tf;
        }
    }

    logminval = log10(minval) - 1.0;

    for (zr=0;zr<psy;zr++) {
        for (zc=0;zc<psx;zc++) {
            tf = 0;
            for (zr2=0;zr2<bsy;zr2++) {
                for (zc2=0;zc2<bsx;zc2++) {
                    ir = zr*bsy+zr2;
                    ic = zc*bsx+zc2;
                    if ((ir >= mat.rows()) || (ic >= mat.cols()))
                        continue;
                    tf2 = fabs(mat( ir, ic ) );
                    if (tf2 > tf)
                        tf = tf2;
                }
            }
            if (tf >= 1.0e-10)
                histo.m_faBin[ zr*psx+zc ] = log10( tf ) - logminval;
            else
                histo.m_faBin[ zr*psx+zc ] = 0;
        }
    }

    histo.WriteGnuplotInput( s, false, false );*/
}



inline std::string FormatBytes( double i ) {

	char buf[64], buf2[64];

	if (i < 0) {
		buf2[0] = '-';
		buf2[1] = 0;
		i = fabs( i );
	} else
		buf2[0] = 0;

	if (i > 1024.0*1024.0*1024.0*2.0)
		sprintf( buf, "%.2f GiB", i/1024.0/1024.0/1024.0 );
	else if (i > 1024.0*1024.0*2.0)
		sprintf( buf, "%.2f MiB", i/1024.0/1024.0 );
	else if (i > 1024.0*2.0)
		sprintf( buf, "%.2f KiB", i/1024.0 );
	else
		sprintf( buf, "%.0f Bytes", i );

	strcat( buf2, buf );

	return std::string( (const char*)buf2 );
}



inline std::string FormatBytes_MB( double i ) {

	char buf[64], buf2[64];

	if (i < 0) {
		buf2[0] = '-';
		buf2[1] = 0;
		i = fabs( i );
	} else
		buf2[0] = 0;

	sprintf( buf, "%10.3f MiB", i/1024.0/1024.0 );

	strcat( buf2, buf );

	return std::string( (const char*)buf2 );
}



inline double ReportMemVar( const CPKMatrixD & mat, const char *s, int depth=1 ) {

    double tf;

    tf = (double)mat.GetRows()*mat.GetCols()*sizeof(double);

    if ((depth >= 0) && (tf >= MEM_LIMIT)) {
        for (int z=0;z<depth;z++)
            pkprintf( "    " );
        pkprintf( "\"%-30s\", MatrixXd(%6d,%6d),         %s.\n",
            s, mat.GetRows(), mat.GetCols(), FormatBytes_MB(tf).c_str() );
    }

    return tf;
}



inline double ReportMemVar_int( const std::vector<int> & mat, const char *s, int depth=1 ) {

    double tf;

    tf = (double)mat.size()*sizeof(int);

    if ((depth >= 0) && (tf >= MEM_LIMIT)) {
        for (int z=0;z<depth;z++)
            pkprintf( "    " );
        pkprintf( "\"%-30s\", MatrixXi(%6d,%6d),         %s.\n",
            s, (int)mat.size(), 1, FormatBytes_MB(tf).c_str() );
    }

    return tf;
}



inline double ReportMemVar( const std::vector<CPKMatrixD> & mat, const char *s, int depth=1 ) {

    double ret=0.0;

    for (int z=0;z<(int)mat.size();z++)
        ret += (double)mat[z].GetRows()*mat[z].GetCols()*sizeof(double);

    if ((depth >= 0) && (ret >= MEM_LIMIT)) {
        for (int z=0;z<depth;z++)
            pkprintf( "    " );
        if (mat.size() != 0)
            pkprintf( "\"%-30s\", MatrixXd(%6d,%6d)[%6d], %s.\n",
                s, mat[0].GetRows(), mat[0].GetCols(), (int)mat.size(), FormatBytes_MB(ret).c_str() );
        else
            pkprintf( "\"%-30s\", MatrixXd(******,******)[%6d], %s.\n",
                s, (int)mat.size(), FormatBytes_MB(ret).c_str() );
    }

    return ret;
}



inline double ReportMemVar( const std::vector<CPKVectorD> & mat, const char *s, int depth=1 ) {

    double ret=0.0;

    for (int z=0;z<(int)mat.size();z++)
        ret += (double)mat[z].GetDim()*sizeof(double);

    if ((depth >= 0) && (ret >= MEM_LIMIT)) {
        for (int z=0;z<depth;z++)
            pkprintf( "    " );
        if (mat.size() != 0)
            pkprintf( "\"%-30s\", VectorXd(%6d,%6d)[%6d], %s.\n",
                s, mat[0].GetDim(), 1, (int)mat.size(), FormatBytes_MB(ret).c_str() );
        else
            pkprintf( "\"%-30s\", VectorXd(******,******)[%6d], %s.\n",
                s, (int)mat.size(), FormatBytes_MB(ret).c_str() );
    }

    return ret;
}



/*
inline double ReportMemVar( const std::vector<Eigen::VectorXi> & mat, const char *s, int depth=1 ) {

    double ret=0.0;

    for (int z=0;z<(int)mat.size();z++)
        ret += (double)mat[z].rows()*mat[z].cols()*sizeof(int);

    if ((depth >= 0) && (ret >= MEM_LIMIT)) {
        for (int z=0;z<depth;z++)
            printf( "    " );
        if (mat.size() != 0)
            printf( "\"%-30s\", VectorXi(%6d,%6d)[%6d], %s.\n",
                s, (int)mat[0].rows(), (int)mat[0].cols(), (int)mat.size(), FormatBytes_MB(ret).c_str() );
        else
            printf( "\"%-30s\", VectorXi(******,******)[%6d], %s.\n",
                s, (int)mat.size(), FormatBytes_MB(ret).c_str() );
    }

    return ret;
}
*/



inline double ReportMemVar( const std::vector<int> & mat, const char *s, int depth=1 ) {

    double ret=0.0;

    ret += (double)mat.size()*sizeof(int);

    if ((depth >= 0) && (ret >= MEM_LIMIT)) {
        for (int z=0;z<depth;z++)
            pkprintf( "    " );
        pkprintf( "\"%-30s\", std::vector<int>       [%6d], %s.\n", s, (int)mat.size(), FormatBytes_MB(ret).c_str() );
    }

    return ret;
}



inline double ReportMemVar( const std::vector<std::vector<int>> & mat, const char *s, int depth=1 ) {

    int z;
    double ret=0.0;

    for (z=0;z<(int)mat.size();z++)
        ret += (double)mat[z].size()*sizeof(int);

    if ((depth >= 0) && (ret >= MEM_LIMIT)) {
        for (int z=0;z<depth;z++)
            pkprintf( "    " );
        pkprintf( "\"%-30s\", std::vector<int>[%6d][%6d], %s.\n", s, (int)mat.size(), (int)mat[0].size(), FormatBytes_MB(ret).c_str() );
    }

    return ret;
}



inline double ReportMemVar( const std::vector<std::vector<std::vector<int>>> & mat, const char *s, int depth=1 ) {

    int z, z2;
    double ret=0.0;

    for (z=0;z<(int)mat.size();z++)
        for (z2=0;z2<(int)mat[z].size();z2++)
            ret += (double)mat[z][z2].size()*sizeof(int);

    if ((depth >= 0) && (ret >= MEM_LIMIT)) {
        for (int z=0;z<depth;z++)
            pkprintf( "    " );
        pkprintf( "\"%-30s\", std::vector<int>[%4d][%4d][%4d], %s.\n", s, (int)mat.size(), (int)mat[0].size(), (int)mat[0][0].size(), FormatBytes_MB(ret).c_str() );
    }

    return ret;
}



inline void DebugPrint_Trunc( const char *s, const CPKMatrixD & mat ) {
    int tr, tc;
    pkprintf( "%s : CPKMatrixD(%d,%d) = \n", s, (int)mat.GetRows(), (int)mat.GetCols() );
    pkprintf( "{ " );
    tr = (int)mat.GetRows();
    if (tr > 25)
        tr = 25;
    tc = (int)mat.GetCols();
    if (tc > 15)
        tc = 15;
    for (int zr=0;zr<tr;zr++) {
        if (zr != 0)
            pkprintf("  ");
        pkprintf("{");
        for (int zc=0;zc<tc;zc++) {
            if (zc != 0)
                pkprintf(",");
            pkprintf(" %9.6f",mat(zr,zc));
        }
        pkprintf(" }");
        if (zr+1==15)
            pkprintf(" }");
        pkprintf("\n");
    }
    pkprintf("\n");
}



inline void DebugPrint( const char *s, const CPKMatrixD & mat ) {

        int zr, zc;
        pkprintf( "@@ %s : CPKMatrixD(%d,%d) = \n",s,(int)mat.GetRows(),(int)mat.GetCols());
        pkprintf("{ ");
        for (zr=0;zr<mat.GetRows();zr++) {
                if (zr == 0)
                        pkprintf("{");
                else
                        pkprintf("  {");
                for (zc=0;zc<mat.GetCols();zc++) {
                        if (zc != 0)
                                pkprintf( "," );
                        pkprintf( " %8.4f", mat(zr,zc) );
                }
                pkprintf(" }");
                if (zr+1<mat.GetRows())
                        pkprintf(",\n");
                else
                        pkprintf(" }\n");
        }
}




inline void DebugPrint( const char *s, const CPKVectorD & vec ) {

        int z;
        pkprintf( "@@ %s : CPKVectorD(%d) = {",s,(int)vec.GetDim());
        for (z=0;z<vec.GetDim();z++) {
                if (z != 0)
                        pkprintf( "," );
                pkprintf( " %8.4f", vec(z) );
        }
        pkprintf(" }\n");
}



/*
inline void DebugPrint( const char *s, const Eigen::VectorXi & vec ) {

    int z;
    printf( "@@ %s : Eigen::VectorXi(%d) = {",s,(int)vec.rows());
    for (z=0;z<vec.rows();z++) {
        if (z != 0)
            printf( "," );
        printf( " %d", vec(z) );
    }
    printf(" }\n");
}
*/



inline void DebugPrint( const char *s, const std::vector<int> & vec ) {

        int z;
        pkprintf( "@@ %s : std::vector<int>(%d) = {",s,(int)vec.size());
        for (z=0;z<(int)vec.size();z++) {
                if (z != 0)
                        pkprintf( "," );
                pkprintf( " %d", vec[z] );
        }
        pkprintf(" }\n");
}




inline void DebugPrint( const char *s, const double & d ) {

        pkprintf( "@@ %s : double = %12.6f\n",s,d);
}



