// ribbit-cli MODEL.bin IDS_FILE OUT.wav [--voice m|f] [--speed s] [--noise noise.f32] [--dur dur.txt] [--bench N]
// IDS_FILE: whitespace-separated ids (with the 0 pads).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#include "ribbit.h"

static void wav(const char* path, const std::vector<float>& a) {
  FILE* f = std::fopen(path, "wb");
  const uint32_t n = uint32_t(a.size()), sr = 24000, br = sr * 2, sz = 36 + n * 2;
  const uint16_t pcm = 1, ch = 1, ba = 2, bits = 16;
  std::fwrite("RIFF", 1, 4, f); std::fwrite(&sz, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
  const uint32_t fl = 16; std::fwrite(&fl, 4, 1, f); std::fwrite(&pcm, 2, 1, f); std::fwrite(&ch, 2, 1, f);
  std::fwrite(&sr, 4, 1, f); std::fwrite(&br, 4, 1, f); std::fwrite(&ba, 2, 1, f); std::fwrite(&bits, 2, 1, f);
  std::fwrite("data", 1, 4, f); const uint32_t ds = n * 2; std::fwrite(&ds, 4, 1, f);
  for (float v : a) { int16_t s = int16_t(std::max(-1.f, std::min(1.f, v)) * 32767.f); std::fwrite(&s, 2, 1, f); }
  std::fclose(f);
}

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: ribbit-cli MODEL.bin IDS OUT.wav [--voice m|f] [--speed s] [--noise f] [--dur f] [--bench N] [--raw f]\n"); return 1; }
  float male = 1, female = 0, speed = 1; float expression = 0.6f; const char *plan_path = nullptr, *noise_path = nullptr, *dur_path = nullptr, *raw_path = nullptr; int bench = 0, threads = 1;
  for (int i = 4; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--voice")) { bool m = argv[i + 1][0] == 'm'; male = m; female = !m; }
    else if (!std::strcmp(argv[i], "--speed")) speed = std::stof(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--noise")) noise_path = argv[i + 1];
    else if (!std::strcmp(argv[i], "--plan")) plan_path = argv[i + 1];
    else if (!std::strcmp(argv[i], "--expr")) expression = std::stof(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--dur")) dur_path = argv[i + 1];
    else if (!std::strcmp(argv[i], "--bench")) bench = std::stoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--raw")) raw_path = argv[i + 1];
    else if (!std::strcmp(argv[i], "--threads")) threads = std::stoi(argv[i + 1]);
  }
  std::vector<int64_t> ids; { std::ifstream f(argv[2]); int64_t v; while (f >> v) ids.push_back(v); }
  auto floats = [](const char* p) { std::vector<float> v; if (p) { std::ifstream f(p, std::ios::binary | std::ios::ate); size_t n = f.tellg() / 4; v.resize(n); f.seekg(0); f.read((char*)v.data(), n * 4); } return v; };
  std::vector<float> noise = floats(noise_path), plan = floats(plan_path);
  auto t0 = std::chrono::steady_clock::now();
  ribbit::Engine e(argv[1], threads);
  auto t1 = std::chrono::steady_clock::now();
  ribbit::Result r = e.synth(ids, male, female, speed, 1, noise_path ? &noise : nullptr, expression, plan_path ? &plan : nullptr);
  auto t2 = std::chrono::steady_clock::now();
  const double first = std::chrono::duration<double>(t2 - t1).count(); double sum = 0;
  for (int b = 0; b < bench; b++) {
    auto a = std::chrono::steady_clock::now(); e.synth(ids, male, female, speed, 1 + b, nullptr, expression);
    sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
  }
  const double took = bench ? sum / bench : first;      // mean after the warm-up run, never best-of
  wav(argv[3], r.audio);
  if (raw_path) { FILE* f = std::fopen(raw_path, "wb"); std::fwrite(r.audio.data(), 4, r.audio.size(), f); std::fclose(f); }
  if (dur_path) { FILE* f = std::fopen(dur_path, "w"); for (int d : r.dur) std::fprintf(f, "%d\n", d); std::fclose(f); }
  const double secs = r.audio.size() / 24000.0;
  std::printf("load %.0f ms | %d ids -> %.2f s audio in %.1f ms (%.0fx real time)\n",
              std::chrono::duration<double, std::milli>(t1 - t0).count(), int(ids.size()), secs, took * 1000, secs / took);
  std::printf("kernels: %s\n", ribbit::kernel_name());
  std::ifstream st("/proc/self/status"); std::string line;
  while (std::getline(st, line)) if (line.rfind("VmHWM", 0) == 0) std::printf("peak memory: %s\n", line.c_str() + 6);
}
