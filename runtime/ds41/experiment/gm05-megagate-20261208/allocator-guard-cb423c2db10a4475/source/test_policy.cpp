#include "policy.hpp"
#include <cassert>
#include <iostream>
int main() {
  using namespace d41_native_guard;
  // All 8192 fact combinations; only the complete set can be accepted.
  for (Mask m = 0; m <= REQUIRED; ++m) {
    assert(bool(finish(m) & ACCEPTED) == (m == REQUIRED));
    assert(!(finish(m | READ_ERROR) & ACCEPTED));
    assert(bool(finish(m | ACCEPTED) & ACCEPTED) == (m == REQUIRED));
  }
  assert(!(finish(0) & ACCEPTED));
  for (int i=0; i<13; ++i) assert(!(finish(REQUIRED & ~(Mask{1}<<i)) & ACCEPTED));
  std::cout << "16384 exhaustively checked bitmasks + forged ACCEPTED cases\n";
}
