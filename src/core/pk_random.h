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


#ifndef INC__PK_RANDOM_H
#define INC__PK_RANDOM_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"

#include <vector>


// Source:  https://github.com/clibs/mt19937ar

/* 
   A C-program for MT19937, with initialization improved 2002/1/26.
   Coded by Takuji Nishimura and Makoto Matsumoto.

   Before using, initialize the state by using init_genrand(seed)  
   or init_by_array(init_key, key_length).

   Copyright (C) 1997 - 2002, Makoto Matsumoto and Takuji Nishimura,
   All rights reserved.                          
   Copyright (C) 2005, Mutsuo Saito,
   All rights reserved.                          

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

     1. Redistributions of source code must retain the above copyright
        notice, this list of conditions and the following disclaimer.

     2. Redistributions in binary form must reproduce the above copyright
        notice, this list of conditions and the following disclaimer in the
        documentation and/or other materials provided with the distribution.

     3. The names of its contributors may not be used to endorse or promote 
        products derived from this software without specific prior written 
        permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


   Any feedback is very welcome.
   http://www.math.sci.hiroshima-u.ac.jp/~m-mat/MT/emt.html
   email: m-mat @ math.sci.hiroshima-u.ac.jp (remove space)
*/



class CPKRandom {
public:

	CPKRandom();


	unsigned int rand() {
		return genrand_int32();
	}


	void srand( unsigned int s ) {
		init_genrand( s );
	}


	unsigned int rand_max() {
		return 0xFFFFFFFF;
	}


	double NormalRand( double mu, double sigma );


	double UniformRand( double mi, double ma );


	double UniformRand();


	PK_INT_TYPE UniformRandInteger( PK_INT_TYPE mi, PK_INT_TYPE ma );


private:

	void init_genrand( unsigned int s );
	void init_by_array( unsigned int init_key[], int key_length );
	unsigned int genrand_int32();
	int genrand_int31();
	double genrand_real1();
	double genrand_real2();
	double genrand_real3();
	double genrand_res53();


	bool m_bGenerate;
	double m_fZ0;
	double m_fZ1;
	std::vector<unsigned int> m_iaMT; /* the array for the state vector  */
	int m_iMTI; /* mti==N+1 means mt[N] is not initialized */
};




template<typename T, typename A> inline void RandomShuffleArray( std::vector<T,A> & arr, CPKRandom & rnd ) {

	int z, i;

	if (arr.size() == 0)
		return;

	for (z=(int)arr.size()-1;z>=1;z--) {

		i = (int)rnd.UniformRandInteger( 0, z );

		T temp = arr[ z ];
		arr[ z ] = arr[ i ];
		arr[ i ] = temp;
	}
}



#endif


