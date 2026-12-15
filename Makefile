CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -pthread

all: engine/ribbit-cli engine/ribbit-g2p

engine/ribbit-cli: engine/ribbit.cpp engine/ribbit.h engine/cli.cpp
	$(CXX) $(CXXFLAGS) engine/ribbit.cpp engine/cli.cpp -o $@

engine/ribbit-g2p: engine/ribbit.cpp engine/ribbit.h engine/g2p_cli.cpp
	$(CXX) $(CXXFLAGS) engine/ribbit.cpp engine/g2p_cli.cpp -o $@

clean:
	rm -f engine/ribbit-cli engine/ribbit-g2p

.PHONY: all clean
