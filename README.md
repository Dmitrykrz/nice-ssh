# 🔑⚡ GPU-Powered Vanity SSH Key Generator

**A GPU-powered generator for "vanity" ed25519 SSH keys** — keys whose public-key
fingerprint *ends in a word you choose*, so `...sexy`, `...Michael`, or `...cool`
shows up right at the tail of the key you paste into GitHub, a server, etc.

Finding such a key means generating and checking enormous numbers of random
keypairs until one lands on your word. This tool does that on the **GPU**: on RTX3060 it
sustains roughly **17 million keys/sec** — the equivalent of running
`ssh-keygen` ~17 million times *every second*. A multi-core CPU fallback is built in for machines
without an NVIDIA GPU.

The output is byte-identical to `ssh-keygen -t ed25519`, so the keys work
anywhere a normal ed25519 key does.

---

## Two ways to search

| Mode | Flag | What it does |
|------|------|--------------|
| **Search by word** | `--word WORD` | Hunt for one specific word at the end of the key (e.g. your name). |
| **Search with a dictionary** | `--database` | Keep any key ending in *any* word from your word list (`words/`). One pass finds matches for thousands of words at once. |

Both share the exact same matching engine — the flag only decides whether the
word list is a single word or the whole dictionary.

---

## Quickstart

```bash
# GPU (fast): find a key ending in "cool"
python mine.py --word cool --gpu

# Dictionary sweep on GPU: keep keys ending in any word in words/
python mine.py --database --gpu
```

Drop `--gpu` to run on CPU (much slower). Matches are saved under `output/`.

## Requirements

```bash
pip install cryptography                 # CPU backend
pip install "cupy-cuda13x[ctk]"          # GPU backend (--gpu); use cupy-cuda12x on older drivers
```

The GPU backend compiles its CUDA kernel at runtime via CuPy/NVRTC — **no CUDA
Toolkit or Visual Studio install needed**, just an NVIDIA GPU and the wheel above.

---

## Commands

### Search by word (`--word`)

```bash
# Single word, case-insensitive (cool / COOL / cOoL all count)
python mine.py --word cool --gpu

# Pretty case only (cool / COOL / Cool)
python mine.py --word cool --gpu --case-good

# Exact case — the key literally ends in "cool"
python mine.py --word cool --gpu --case-sensitive

# Find several keys for the same word
python mine.py --word sexy --gpu --count 3
```

### Search with a dictionary (`--database`)

`--database` reads **every `*.txt` file in `words/`** and keeps any key whose tail
matches any word. Drop in a new `*.txt` and it's picked up automatically — no code
change. The repo ships with a small example word list (`sexy`, `admin`, `cool`,
and 20 common names); see [Preparing your own word list](#preparing-your-own-word-list).

```bash
# Dictionary sweep
python mine.py --database --gpu

# Keep at most 2 keys per word (so common short words don't flood output/)
python mine.py --database --gpu --per-word-count 2

# Pretty case only, with a bigger budget
python mine.py --database --gpu --case-good --max-tries 50000000
```

### Case handling (mutually exclusive)

- *(default)* **case-insensitive** — any case counts; the tail may read `sExY`.
- `--case-good` — accept only **pretty** case: all-lower (`cool`), all-UPPER
  (`COOL`), or Titlecase (`Cool`). Rejects mixed junk. (Great for name lists, where
  `--case-title` keeps only Titlecase like `Michael`.)
- `--case-sensitive` — the tail must match with exact case. Rarest (~32× harder
  per character than case-insensitive).
- `--case-title` — accept only Titlecase tails (`Michael`, not `michael`).

### All options

| Flag | Default | Description |
|------|---------|-------------|
| `--word WORD` | — | Single-word mode (mutually exclusive with `--database`). |
| `--database` | — | Dictionary mode (mutually exclusive with `--word`). |
| `--gpu` | off | Use the CUDA GPU backend (much faster). |
| `--case-good` | off | Accept only all-lower / all-UPPER / Titlecase tails. |
| `--case-title` | off | Accept only Titlecase tails (e.g. for a name list). |
| `--case-sensitive` | off | Require exact case. |
| `--max-tries` | `10M` (word) / `1M` (database) | Give up after roughly this many keys. |
| `--count` | `1` (word) / unlimited (database) | Stop after this many matches. |
| `--per-word-count` | unlimited | `[--database]` Stop **saving** a word after this many hits; other words keep going. |
| `--comment` | the matched word | Comment appended to the `.pub` line. |
| `--procs` | `6` | CPU worker processes (ignored on GPU). |
| `--backend` | `cpu` | `cpu` or `gpu` (overrides `--gpu`). |
| `--device` | `0` | `[gpu]` CUDA device index. |
| `--batch` | `1048576` | `[gpu]` keys generated per kernel launch. |
| `--threads-per-block` | `256` | `[gpu]` CUDA threads per block. |

### Output layout (always under `output/`)

| Mode | Saved as |
|------|----------|
| `--word` | `output/<word>` + `output/<word>.pub` |
| `--database` | `output/<n>char/<word>` + `output/<n>char/<word>.pub` |

Private keys are in OpenSSH format. Existing files are never overwritten —
duplicates get `_1`, `_2`, … suffixes.

### Using a minted key

```bash
ssh-add output/cool            # load the private key
cat output/cool.pub            # the public key to paste into GitHub etc.
```

### Runtime output

The miner prints a difficulty estimate at startup, every match as it lands
(the word, its length, and the public key's last 10 chars), a periodic progress
line, and a final summary:

```
  [MATCH #3] 'Michael' (7)  ...x9k1Michael
25M tries, Progress 42%, 17.0M keys/sec, hits 3
done: 1116 match(es) in ~50,000,000 tries, 2.9s (17,000,000 keys/sec)
```

---

## Preparing your own word list

`prepare_words.py` builds the `words/` dictionary that `--database` reads. It takes
a plain source file (one word per line), drops any word containing a digit, and
splits the rest by length into `words/4char.txt`, `words/5char.txt`,
`words/6char.txt`, `words/7char.txt`.

```bash
python prepare_words.py                 # reads words.txt (the default)
python prepare_words.py my_names.txt    # or point it at another file
```

```
words/4char.txt: 8 words
words/5char.txt: 6 words
words/6char.txt: 5 words
words/7char.txt: 4 words

read 23 words, kept 23 after dropping ones with digits
```

Notes:

- **Very short words are skipped on purpose.** With thousands of 3-letter words,
  almost every key would match one, so they're pure noise. Lengths are set by
  `LENGTHS` at the top of the script (currently `4,5,6,7`) — edit and re-run to
  change them.
- Words must be pure `a–z` to appear in a base64 tail. Only digits are stripped,
  so a source with hyphens/apostrophes (`co-op`, `don't`) will carry dead entries
  that can never match. Keep the source clean.
- `mine.py --database` reads **whatever files end up in `words/`**, so re-running
  `prepare_words.py` (or dropping in your own `*.txt`) is all you need.

> **Note on word lengths and the GPU:** the GPU matches words via a per-length
> base-26 bitset costing 26ⁿ bits, so `--database` word lengths are capped at
> **4–7** on GPU (a length-8 set would need ~26 GB). Words outside 4–7 raise a
> clear error — run those on the CPU backend, which has no cap.

---

## Difficulty — case & length

Expected tries scale steeply with word length, and case-sensitive is ~32× harder
per character. At ~17M keys/sec on GPU:

| Word length | Case-insensitive (tries / time) | Case-sensitive (tries / time) |
|-------------|---------------------------------|-------------------------------|
| 4 | ~1 M / instant | ~17 M / ~1 sec |
| 5 | ~34 M / ~2 sec | ~1.1 B / ~1 min |
| 6 | ~1.1 B / ~1 min | ~69 B / ~1 hour |

These are **means**. The wait is geometrically distributed (high variance): the
*median* is ~0.69× the mean, so ~63% of runs finish under the expected number —
and unlucky ones can take 3×+. Two fast hits in a row is normal variance, not a bug.

---

## How it works

`mine.py` generates ed25519 keypairs and keeps the ones whose public-key base64
**tail** is in the word list, checking the **longest tail first** so a longer word
wins over a shorter one nested inside it. Each worker draws one secret base from
`os.urandom` and derives every seed as `sha256(base + counter)`, so randomness is
never the bottleneck — the limit is the elliptic-curve math.

The GPU backend (`ed25519_kernel.cu`, compiled at runtime) does SHA-256 seed
derivation, SHA-512, scalar clamping, a precomputed fixed-base window scalar
multiplication, point packing, and the base64-tail match entirely on the GPU,
pushing only the *matching counters* back to the host. The host then recomputes
each hit with the `cryptography` library, **re-verifies the tail**, and only then
writes the files — so a kernel bug can never produce a wrong key, just a discarded
false positive. Validate the kernel against `cryptography` any time:

```bash
python gpu_miner.py --selftest
```

### Project layout

| Path | Purpose |
|------|---------|
| `mine.py` | The miner — `--word` (one word) or `--database` (dictionary). |
| `gpu_miner.py` | CUDA backend engine + `--selftest`. |
| `ed25519_kernel.cu` | The CUDA kernel (keygen + matching), compiled at runtime. |
| `prepare_words.py` | Builds `words/<n>char.txt` from a source word list. |
| `words.txt` | Example source word list (one word per line). |
| `words/` | Word files read by `--database` (any `*.txt`). |
| `output/` | Matched keypairs (created on first run). |
