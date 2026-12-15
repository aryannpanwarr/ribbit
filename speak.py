"""Text in, WAV out, on a PC.

    pip install "misaki[en]"
    python speak.py "Hello there. This is Ribbit." hello.wav --voice f

Pronunciation comes from misaki (the same dictionaries the voice was trained with).
Words misaki does not know are looked up in oov_table.tsv (the readings used in training), then
Ribbit's own word guesser (g2p.bin) guesses the rest instead of skipping them.
The Android app uses a Kotlin port of the same steps.
"""
import argparse, os, re, subprocess, sys, tempfile, wave

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_IDS = 510  # longest piece the engine takes in one call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", help="text to read, or @file.txt")
    ap.add_argument("out", help="output .wav (24 kHz mono)")
    ap.add_argument("--voice", choices=["m", "f"], default="m")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model", default=os.path.join(HERE, "models", "ribbit.bin"))
    ap.add_argument("--g2p", default=os.path.join(HERE, "models", "g2p.bin"))
    ap.add_argument("--bin", default=os.path.join(HERE, "engine"))
    a = ap.parse_args()
    text = open(a.text[1:], encoding="utf-8").read() if a.text.startswith("@") else a.text

    vocab = {}
    for line in open(os.path.join(HERE, "tokens.txt"), encoding="utf-8"):
        if line.strip():
            sym, i = line.rstrip("\n").rsplit(" ", 1)
            vocab[sym or " "] = int(i)

    table = dict(l.rstrip("\n").split("\t", 1) for l in open(os.path.join(os.path.dirname(a.g2p), "oov_table.tsv"), encoding="utf-8") if "\t" in l)

    sys.path.insert(0, HERE)
    from japanese_names import romaji

    def guess(tk):  # misaki calls this for words it does not know: Japanese names, the training-time table, then the guesser
        if romaji(tk.text):
            return romaji(tk.text), 1
        if tk.text in table:
            return table[tk.text], 1
        out = subprocess.run([os.path.join(a.bin, "ribbit-g2p"), a.g2p, tk.text], capture_output=True, text=True).stdout
        ps = out.split("\t", 1)[1].strip() if "\t" in out else ""
        return (ps or None), 1

    from misaki import en
    g2p = en.G2P(trf=False, british=False, fallback=guess)

    pieces = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        ps, _ = g2p(para)
        ids = [vocab[c] for c in ps if c in vocab]
        while ids:  # cut long paragraphs at spaces
            if len(ids) <= MAX_IDS:
                pieces.append(ids); break
            cut = max((k for k in range(MAX_IDS) if ids[k] == vocab[" "]), default=MAX_IDS)
            pieces.append(ids[:cut]); ids = ids[cut + 1:]

    frames = b""
    with tempfile.TemporaryDirectory() as tmp:
        for k, ids in enumerate(pieces):
            idf, wf = os.path.join(tmp, f"{k}.txt"), os.path.join(tmp, f"{k}.wav")
            open(idf, "w").write(" ".join(map(str, [0] + ids + [0])))
            subprocess.run([os.path.join(a.bin, "ribbit-cli"), a.model, idf, wf, "--voice", a.voice,
                            "--speed", str(a.speed), "--threads", str(a.threads)], check=True, capture_output=True)
            with wave.open(wf) as w:
                frames += w.readframes(w.getnframes())
            if k + 1 < len(pieces):
                frames += b"\0\0" * 12000  # half a second between paragraphs
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(frames)
    print(f"{a.out}: {len(frames) / 48000:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
