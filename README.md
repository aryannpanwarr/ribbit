# Ribbit

**A 9.4 MB English text-to-speech model for phones.** Two voices (male and female), one file,
its own small C++ engine, no ONNX Runtime or espeak. It is the voice inside the Android app
[Audio Read](https://github.com/aryannpanwarr/audio-read).

Model weights and audio samples: **[Hugging Face](https://huggingface.co/aryanpanwar/ribbit)** ·
Licence: Apache-2.0

![Ribbit vs Kokoro on a OnePlus 11R](docs/bench.png)

---

## How it was made

**The idea.** Take a large, excellent voice and copy it into a tiny one. Qwen3-TTS (1.7 billion
parameters, needs a graphics card) read 99,500 sentences aloud in two voices: 125 hours of
speech. Ribbit (8.9 million parameters, about 190 times fewer) was trained to imitate all of it.
The voices belong to no one: they were designed from short text descriptions, not cloned from
people. The sentences came from Tatoeba (everyday speech), Project Gutenberg (books) and a set
written to be full of numbers.

**The model.** Four parts, run in order:
- **Encoder** (1.8 M): reads the sentence as speech sounds.
- **Planner** (0.7 M): sets how long, how high and how loud each sound is. It samples rather
  than always taking the average, which is where the expression comes from.
- **Decoder** (1.9 M): draws the sound as a mel spectrogram in a few flow-matching steps.
- **Vocoder** (4.4 M, half the model): turns the spectrogram into audio. It first reads the
  pitch, builds a pulse train at that pitch, then shapes it. An earlier vocoder without this
  pulled the low male voice onto 93.75 Hz, the model's own frame rate; this design fixed it
  (steady notes now stay within 0.2 semitones, down to 75 Hz).

**The engine.** No ONNX Runtime, no general ML library: one C++ file under 800 lines, 8-bit
weights, ARM kernels picked at startup to suit the phone's processor (i8mm, sdot or plain NEON;
identical output). Its full-precision path matches the PyTorch model to 53–64 dB.

**Pronunciation.** Words are turned into sounds with misaki's dictionaries. Words not in them go
to Ribbit's own 2.7 MB guesser instead of espeak. The guesser is good at English and bad at
other languages: it read the Japanese name "Kaede" as "keed". That is a pronunciation fault,
not a voice fault, so a rule now reads romanized Japanese names first (`japanese_names.py`;
"Kaede" becomes kah-AY-day). It fires only on names that look clearly Japanese, so English
names like Amanda or Marie are left to the guesser.

**Results.** On 30 held-out sentences, an automatic naturalness score (UTMOS) puts Ribbit at
4.39 (male) and 4.47–4.48 (female), against the teacher's 4.46 and 4.51. A speech recognizer
gets about 1 word in 100 wrong, as with the teacher. On a OnePlus 11R it speaks 24–52× faster
than real time in about 40 MB of memory, about 3× Kokoro-7M on one core. In a blind test (one listener, five sentences per
voice), Ribbit's male voice was preferred over Qwen's 3 times out of 5, and Qwen's female over
Ribbit's 3 times out of 5. That is a sanity check, not proof that Ribbit equals Qwen.

**Next.** The female voice is slightly rough and pauses a little too briefly. Version 2 is
aimed at that.

---

## Quick start (Linux / macOS)

```bash
git clone https://github.com/aryannpanwarr/ribbit && cd ribbit
make                                   # builds engine/ribbit-cli and engine/ribbit-g2p
# download ribbit.bin, g2p.bin and oov_table.tsv from Hugging Face into models/
pip install "misaki[en]"
python speak.py "The ferry left an hour late, as it always did." out.wav --voice f
```

Options: `--voice m|f`, `--speed 1.0`, `--threads 2`. Text can come from a file: `@book.txt`.
Output is 24 kHz mono WAV.

On a PC, pronunciation comes from the Python misaki package. The app uses a Kotlin port of it,
so a few small words can get slightly different stress than on the phone.

## Android

`android/ribbit_jni.cpp` is the JNI glue Audio Read uses (rename the functions to match your
package). Build for arm64:

```bash
aarch64-linux-android24-clang++ -shared -fPIC -O3 -march=armv8-a -std=c++17 -static-libstdc++ \
  -Wl,--gc-sections -Wl,-z,max-page-size=16384 engine/ribbit.cpp android/ribbit_jni.cpp -o libribbit.so
```

The Kotlin side (text to sounds, playback, word timing) is in Audio Read:
`native/AudioReadNative/android/app/src/main/java/com/audioreadnative/ribbit/`.

## Files

| File | Size | What it is |
|---|---|---|
| `ribbit.bin` | 9.4 MB | The model: both voices, 8.9 M parameters, 8-bit weights |
| `g2p.bin` | 2.7 MB | Guesses how unknown words sound |
| `oov_table.tsv` | 0.1 MB | Readings of unknown words used during training |
| `tokens.txt` | 1 KB | Sound symbol → id |
| `engine/` | | C++ engine (`ribbit.cpp`, `ribbit.h`), command-line tools |

## Numbers

**Quality**: 30 held-out sentences per voice, the same for all models.
UTMOS is an automatic naturalness score (higher is better). Word errors are measured with a
speech recognizer (lower is better).

| | Naturalness (UTMOS) | Word errors |
|---|---|---|
| Qwen3-TTS 1.7B (teacher), male / female | 4.46 / 4.51 | 1.3% / 0.7% |
| **Ribbit**, male / female | **4.39 / 4.47–4.48** | **1.1–1.5% / 0.9–1.4%** |
| Kokoro-7M (the voice Audio Read used before) | 4.26 | 3.0% |

Ribbit's ranges cover its calmest and most expressive settings; the app uses a setting between them.

**Speed and memory**: OnePlus 11R (Snapdragon 8+ Gen 1), on battery, cooled to 30 °C first,
same 10 sentences, pinned to the same CPU cores, mean of 3 runs after a warm-up, all models in
one session (15 Dec 2026). Speed = seconds of speech made per second of work.

| | 1 core | 4 cores | Peak memory | Model file |
|---|---|---|---|---|
| **Ribbit** (male / female) | **23.7× / 24.5×** | **47.6× / 52.0×** | **38 / 41 MB** | 9.4 MB |
| Kokoro-7M, int8 | 7.8× | 23.4× | 159 MB | 8.7 MB |
| Kokoro-82M, int8 | 0.8× | 1.2× | 586 MB | 114 MB + 28 MB voices |
| Kokoro-82M, full precision | 0.6× | 1.2× | 629 MB | 326 MB + 28 MB voices |

Notes, so nobody is misled:
- Kokoro-7M on 4 cores was unsteady: across four runs it measured about 23× twice and about 12×
  twice, on every sentence. The table shows its better result. Ribbit measured 47–49× each time.
- Times start from sound ids, so turning text into sounds is not included for any model.
- Kokoro ran in ONNX Runtime. Ribbit ran in its own engine.
- Everything a voice needs on the phone (model, runtime, pronunciation data) is 17.3 MB for
  Ribbit and 41 MB for Kokoro-7M, as shipped in Audio Read 1.1.0 and 1.0.1.
- One phone only. Slower phones are not measured yet.
- The blind test above was one listener and five sentences per voice. It is a sanity check,
  not evidence that Ribbit equals Qwen.
- Raw logs: `docs/phone_bench.txt`.

## Known limits

- English only, two voices.
- Words that are not in the dictionary are guessed. A rule reads most romanized Japanese names
  properly; other non-English names are often guessed wrong.
- The female voice is slightly rough and pauses a little less than the teacher.
- The training code is not published yet. The training data (125 hours, both voices) will be
  published separately.

## Licence and credits

Code and weights: Apache-2.0.

- Voices and training audio made with [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
  (Apache-2.0). The voices were designed from text descriptions; they are not real people.
- Pronunciation dictionaries from [misaki](https://github.com/hexgrad/misaki) (Apache-2.0).
- Training sentences from [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR) and
  [Project Gutenberg](https://www.gutenberg.org) (public domain).
- Kokoro models are used here only for comparison.
