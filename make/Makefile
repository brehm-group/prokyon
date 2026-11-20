# Prokyon Makefile

# Edit the follwing lines according to your needs

# Your C++ compiler
#CC          = clang-19
#CXX         = clang++-19
CXX         = g++
CC          = gcc


# You should not need to edit the following part

#INCLUDE     = -Icontrib/freetype/include

CFLAGS      = -g -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -Og -fsigned-char
CXXFLAGS    = -g -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -std=c++17 -Og -fsigned-char

#CFLAGS_OMP      = -g -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -Og -fsigned-char -fopenmp
#CXXFLAGS_OMP    = -g -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -std=c++17 -Og -fsigned-char -fopenmp
CFLAGS_OMP      = -DNDEBUG -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -Ofast -flto -fno-finite-math-only -fsigned-char -march=native -fopenmp $(INCLUDE)
CXXFLAGS_OMP    = -DNDEBUG -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -std=c++17 -Ofast -flto -fno-finite-math-only -fsigned-char -march=native -fopenmp $(INCLUDE)

CFLAGS_REL      = -DNDEBUG -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -Ofast -flto -fno-finite-math-only -fsigned-char -march=native -DNDEBUG $(INCLUDE)
CXXFLAGS_REL    = -DNDEBUG -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -std=c++17 -Ofast -flto -fno-finite-math-only -fsigned-char -march=native -DNDEBUG $(INCLUDE)

CFLAGS_CLANG      = -DNDEBUG -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -O3 -ffast-math -flto -fsigned-char -march=native -Wno-nan-infinity-disabled $(INCLUDE)
CXXFLAGS_CLANG    = -DNDEBUG -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -std=c++17 -O3 -ffast-math -flto -fsigned-char -march=native -Wno-nan-infinity-disabled $(INCLUDE)

# -ldl: dladdr() before glibc 2.34
LDFLAGS     = -ldl

SRCX  = $(wildcard src/core/*.cpp)
SRCX += $(wildcard src/interface/*.cpp)
SRCX += $(wildcard src/tools/*.cpp)
SRCX += $(wildcard src/xflare/*.cpp)
SRCX += $(wildcard src/xflare/descriptors/*.cpp)
SRCX += $(wildcard src/xflare/kernels/*.cpp)
SRCX += $(wildcard contrib/l-bfgs-b-c/*.cpp)
OBJX = $(SRCX:%.cpp=%.o)

SRC  = $(wildcard contrib/cg/*.c)
OBJ = $(SRC:%.c=%.o)

BIN = prokyon

all: executable

release: CFLAGS = $(CFLAGS_REL)
release: CXXFLAGS = $(CXXFLAGS_REL)
release: executable

omp: CFLAGS = $(CFLAGS_OMP)
omp: CXXFLAGS = $(CXXFLAGS_OMP)
omp: executable

cla: CC = clang-19
cla: CXX = clang++-19
cla: CFLAGS = $(CFLAGS_CLANG)
cla: CXXFLAGS = $(CXXFLAGS_CLANG)
cla: executable

executable: $(OBJ) $(OBJX)
	$(CXX) $(CXXFLAGS) -o $(BIN) $(OBJ) $(OBJX) $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

.PHONY: clean
clean:
	rm -f $(BIN) $(OBJ) $(OBJX)

.PHONY: distclean
distclean:
	rm -f $(BIN) $(OBJ) $(OBJX)


