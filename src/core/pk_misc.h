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


#ifndef INC__PK_MISC_H
#define INC__PK_MISC_H

// This file must always be the first include
#include "../pk_config.h"



class CPKInstance;



int InitializeProkyon_Early();


int FinalizeProkyon();


int CreateProkyonInstance( CPKInstance **ppinst );


int DestroyProkyonInstance( int instance );


int GetBannerLineCount();


// Without indentation and line break, NULL if idx is out of range
const char* GetBannerLine( int idx );


void WriteHeader( CPKInstance & inst );



#endif


