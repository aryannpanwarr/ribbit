// g2p-cli G2P.bin word...   prints word<TAB>phonemes
#include <cstdio>
#include "ribbit.h"
int main(int argc, char** argv) {
  ribbit::G2P g(argv[1]);
  for (int i = 2; i < argc; i++) std::printf("%s\t%s\n", argv[i], g.guess(argv[i]).c_str());
}
