# Ribbit

**A 9.4 MB English text-to-speech model for phones.** Two voices (male and female), one file,
its own small C++ engine, no ONNX Runtime or espeak. It is the voice inside the Android app
[Audio Read](https://github.com/aryannpanwarr/audio-read).

Model weights and audio samples: **[Hugging Face](https://huggingface.co/HF_USER/ribbit)** ·
Licence: Apache-2.0

![Ribbit vs Kokoro on a OnePlus 11R](docs/bench.png)

---

## A review of *The Frog Who Read Aloud*

*Being an account of the long essay in which the author explains how Ribbit was made.*

Of the essays our century has produced on the art of making machines speak, few are so brief in
their subject and so long in their telling as *The Frog Who Read Aloud*. Its subject fits in a
sentence: a voice of nine megabytes that reads books on a phone. Its telling does not. I will try
to summarize it, conscious that every summary is a betrayal, and that this one will be shorter
than the essay and therefore, by the essay's own argument, better.

The essay opens, as it must, with Pierre Menard. Menard did not want to write *another* Quixote;
he wanted to write *the* Quixote, word for word, by his own means. The author confesses an
ambition no less absurd. Qwen3-TTS, a model of 1.7 billion parameters, speaks English
beautifully, on a graphics card. The author wanted that same voice, sound for
sound, from a model of 8.9 million parameters, about one hundred and ninety times fewer,
running on the processor of an ordinary phone. Menard had his memory of Cervantes; the author
had something more servile and more honest: Qwen was made to read aloud, for days, about 99,500
sentences in two voices, 125 hours of speech, and a much smaller model was taught to imitate
every hour of it. The essay calls this distillation. A less charitable reader would call it
copying, and the essay, to its credit, does not object.

The two voices, the essay is careful to note, belong to no one. They were not cloned from
living people; they were *designed*, described to Qwen in a few lines of prose (one of them as a dry
British documentary narrator) and brought into being from the description, as Tlön was brought
into being by its encyclopedia. The sentences they read were taken from three places: the
Tatoeba collection of everyday sentences, the public-domain books of Project Gutenberg, and a
set of sentences full of numbers, written for the purpose, because a voice that reads books must
one day say "1847" without hesitation.

The middle of the essay is a treatise in four parts, like the ones the Schoolmen wrote on the
soul. An **encoder** (1.8 million parameters) reads the sounds of the sentence. A **planner**
(0.7 million) decides how long, how high and how loud each sound should be. It does not simply
choose the average; it samples, as a human reader varies. A **decoder**
(1.9 million) draws a picture of the sound, a mel spectrogram, in a few steps of flow matching.
A **vocoder** (4.4 million, half the weight of the whole) turns the picture into a waveform.

It is the vocoder that gives the essay its one dramatic chapter. For a while, the author tells us,
the low male voice hummed. Its pitch had collapsed onto 93.75 Hz, which is not a
note any narrator sings but the rate at which the model draws its pictures: the voice had begun
to speak at the speed of its own frames, the way a man who stares long enough at a mirror
begins to resemble it. The cure was to rebuild the vocoder around pitch itself. The new one,
which the essay calls PitchVoc, first reads the pitch from the picture, then builds the sound
from a train of pulses at that pitch, and only then shapes it. After that, the essay reports,
steady notes stayed within a fifth of a semitone of where they should be, down to 75 Hz.

The chapter on the engine is the one engineers will read and the others will skip. The model
does not run inside a general machine-learning runtime. It runs in a single C++ file of under
eight hundred lines, with 8-bit weights and hand-written ARM kernels, chosen when the program
starts according to what the phone's processor can do. The author checked its
full-precision version against the original PyTorch model: the difference between them sits
53–64 dB below the sound itself. The cartographers of
Borges's empire drew a map the size of the territory; this map is a hundred and ninety times
smaller than its territory, and its smallness is the point.

There is a chapter on pronunciation, and it is the most candid. Before a voice can speak a word
it must know how the word sounds, and for this Ribbit uses the dictionaries of misaki and, for
words no dictionary contains, a small guesser of its own (2.7 MB) in place of the usual espeak.
The guesser is good with English and bad with everything else. The essay admits, with a
frankness I found moving, that it reads the Japanese name *Kaede* as "keed". More training of
the voice will not fix this; the fault is in the guess, not in the voice.

The evidence comes at the end, in tables, and I reproduce them below. The essay is scrupulous
about what they show and what they do not. An automatic judge of naturalness (UTMOS) scores
Ribbit's male voice at 4.39 against the teacher's 4.46, and the female at 4.47–4.48 against
4.51. A speech recognizer mishears about one word in a hundred, as it does with the teacher. On
the author's own phone Ribbit speaks between 18 and 38 times faster than real time, using about
40 MB of memory. There was also a blind test: the author, listening to five sentences per
voice without knowing which was which, preferred Ribbit's male voice to Qwen's three times out
of five, and Qwen's female voice to Ribbit's three times out of five. The essay, more careful
than this reviewer, insists that a tribunal of one listener and ten sentences proves nothing,
and asks not to be quoted as saying that Ribbit equals Qwen. I do not quote it so.

The essay ends, as such essays must, with a promise of a second version. The female voice, the
author writes, is still a little rough, and pauses a little too briefly between thoughts. A
second version is to be trained. In the meantime, the first is in the app and in this
repository, and it reads.

I should add that *The Frog Who Read Aloud* has not been written. Like the novels of Herbert
Quain, it exists only in the review. Everything above about the essay is invented; everything
above about Ribbit was measured. The files are below.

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

**Speed and memory**: OnePlus 11R, same 10 sentences, pinned to the same CPU cores, mean of 3
runs after a warm-up. Speed = seconds of speech made per second of work.

| | 1 core | 4 cores | Peak memory | Model file |
|---|---|---|---|---|
| **Ribbit** (male / female) | **17.7× / 18.3×** | **35.7× / 37.8×** | **38 / 41 MB** | 9.4 MB |
| Kokoro-7M, int8 | 7.5× | 22.7× | 160 MB | 8.7 MB |
| Kokoro-82M, int8 | 0.8× | 1.1× | 586 MB | 114 MB + 28 MB voices |

Notes, so nobody is misled:
- Ribbit was measured on 14 Dec 2026, Kokoro on 12 Dec 2026, with the same phone, sentences and
  cores. The Ribbit run had the phone connected by USB, with short pauses between tests; the Kokoro
  run was on battery with 60 s cool-downs. A single side-by-side run will replace these numbers.
- Times start from sound ids, so turning text into sounds is not included for any model.
- Kokoro ran in ONNX Runtime. Ribbit ran in its own engine.
- Everything a voice needs on the phone (model, runtime, pronunciation data) is 17.3 MB for
  Ribbit and 41 MB for Kokoro-7M, as shipped in Audio Read 1.1.0 and 1.0.1.
- One phone (Snapdragon 8+ Gen 1). Slower phones are not measured yet.
- The blind test above was one listener and five sentences per voice. It is a sanity check,
  not evidence that Ribbit equals Qwen.

## Known limits

- English only, two voices.
- Words that are not in the dictionary are guessed, and names from other languages are often
  guessed wrong (Japanese names are read as if they were English).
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
