// JNI binding for Audio Read: com.audioreadnative.ribbit.RibbitNative
#include <errno.h>
#include <jni.h>
#include <sched.h>

#include <cstring>
#include <stdexcept>

#include "ribbit.h"

extern "C" {

JNIEXPORT jlong JNICALL Java_com_audioreadnative_ribbit_RibbitNative_load(JNIEnv* env, jclass, jstring path, jint threads) {
  const char* p = env->GetStringUTFChars(path, nullptr);
  ribbit::Engine* e = nullptr;
  try { e = new ribbit::Engine(p, threads); } catch (const std::exception&) { e = nullptr; }
  env->ReleaseStringUTFChars(path, p);
  return reinterpret_cast<jlong>(e);
}

// ids: model ids with the 0 pads. durOut: same length, receives frames per id. Returns the audio.
JNIEXPORT jfloatArray JNICALL Java_com_audioreadnative_ribbit_RibbitNative_synth(JNIEnv* env, jclass, jlong h, jlongArray ids,
                                                                                 jfloat male, jfloat female, jfloat speed, jlongArray durOut) {
  auto* e = reinterpret_cast<ribbit::Engine*>(h);
  const jsize n = env->GetArrayLength(ids);
  std::vector<int64_t> v(n);
  env->GetLongArrayRegion(ids, 0, n, reinterpret_cast<jlong*>(v.data()));
  static uint64_t seed = 1;
  ribbit::Result r = e->synth(v, male, female, speed, seed++);
  std::vector<jlong> d(r.dur.begin(), r.dur.end());
  if (env->GetArrayLength(durOut) >= jsize(d.size())) env->SetLongArrayRegion(durOut, 0, jsize(d.size()), d.data());
  jfloatArray out = env->NewFloatArray(jsize(r.audio.size()));
  env->SetFloatArrayRegion(out, 0, jsize(r.audio.size()), r.audio.data());
  return out;
}

JNIEXPORT void JNICALL Java_com_audioreadnative_ribbit_RibbitNative_free(JNIEnv*, jclass, jlong h) {
  delete reinterpret_cast<ribbit::Engine*>(h);
}

}  // extern "C"

// ---- unknown-word guesser
extern "C" {
JNIEXPORT jlong JNICALL Java_com_audioreadnative_ribbit_RibbitNative_g2pLoad(JNIEnv* env, jclass, jstring path) {
  const char* p = env->GetStringUTFChars(path, nullptr);
  ribbit::G2P* g = nullptr;
  try { g = new ribbit::G2P(p); } catch (const std::exception&) { g = nullptr; }
  env->ReleaseStringUTFChars(path, p);
  return reinterpret_cast<jlong>(g);
}
JNIEXPORT jstring JNICALL Java_com_audioreadnative_ribbit_RibbitNative_g2pGuess(JNIEnv* env, jclass, jlong h, jstring word) {
  const char* w = env->GetStringUTFChars(word, nullptr);
  std::string r = reinterpret_cast<ribbit::G2P*>(h)->guess(w);
  env->ReleaseStringUTFChars(word, w);
  return r.empty() ? nullptr : env->NewStringUTF(r.c_str());
}
}

// Pin a thread (tid 0 = the caller) to the given CPUs, so synthesis stays on the phone's fast cores. Returns 0 or errno.
extern "C" JNIEXPORT jint JNICALL Java_com_audioreadnative_ribbit_CpuAffinity_pinThread(JNIEnv* env, jclass, jint tid, jintArray cpus) {
  cpu_set_t set; CPU_ZERO(&set);
  std::vector<jint> ids(env->GetArrayLength(cpus)); env->GetIntArrayRegion(cpus, 0, jsize(ids.size()), ids.data());
  for (jint i : ids) if (i >= 0 && i < CPU_SETSIZE) CPU_SET(i, &set);
  return sched_setaffinity(tid, sizeof(set), &set) == 0 ? 0 : errno;
}
