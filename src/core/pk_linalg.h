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


#ifndef INC__PK_LINALG_H
#define INC__PK_LINALG_H

// This file must always be the first include
#include "../pk_config.h"



#include "pk_linalg_eigen.h"


typedef CPKLinAlg_Eigen CPKLinAlg;

typedef CPKLAVectorD_Eigen  CPKLAVectorD;
typedef CPKLAVectorC_Eigen  CPKLAVectorC;

typedef CPKLAMatrixD_Eigen  CPKLAMatrixD;
typedef CPKLAMatrixF_Eigen  CPKLAMatrixF;
typedef CPKLAMatrixC_Eigen  CPKLAMatrixC;
typedef CPKLAMatrixCF_Eigen CPKLAMatrixCF;

template <typename basetype>
using CPKLAMatrixCustom = CPKLAMatrixCustom_Eigen<basetype>;

template <typename basetype>
using CPKLAMatrixComplexCustom = CPKLAMatrixComplexCustom_Eigen<basetype>;



#endif



