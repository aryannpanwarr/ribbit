// Ribbit native engine: phoneme ids -> 24 kHz audio + per-id durations. No dependencies.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ribbit {
bool has_dotprod();   // true when the int8 kernels use ARMv8.2 sdot
const char* kernel_name();   // "i8mm", "sdot", "neon" or "scalar"

struct Result {
  std::vector<float> audio;     // 24 kHz mono
  std::vector<int32_t> dur;     // frames per input id (hop 256 samples), drives word highlighting
};

class Engine {
 public:
  // Loads ribbit.bin (from pack.py). Throws std::runtime_error on a bad file.
  explicit Engine(const std::string& path, int threads = 1);
  ~Engine();
  // ids: misaki ids with 0 at both ends. voice: mix weights (male, female). speed: 1 = normal.
  // noise: optional (T x 100) standard normals for exact reference tests; otherwise seeded RNG.
  Result synth(const std::vector<int64_t>& ids, float male, float female, float speed = 1.f,
               uint64_t seed = 1, const std::vector<float>* noise = nullptr,
               float expression = 0.6f, const std::vector<float>* plan_noise = nullptr);
  // expression: how varied the delivery is, 0 = flat, 1 = as varied as the recordings (only for models with a delivery planner).
  // plan_noise: optional (ids x 3) standard normals, for reference tests.
  static constexpr int kSampleRate = 24000, kHop = 256;

 private:
  struct Impl;
  Impl* p_;
};

// Ribbit's unknown-word guesser: spelling -> misaki phonemes, for words missing from the dictionaries.
class G2P {
 public:
  explicit G2P(const std::string& path);   // g2p.bin from pack_g2p.py
  ~G2P();
  std::string guess(const std::string& word) const;   // "" when the word has symbols the model does not know
 private:
  struct Impl;
  Impl* p_;
};

}  // namespace ribbit
