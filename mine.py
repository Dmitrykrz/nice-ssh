"""Vanity ed25519 SSH key miner (multiprocess).

Generates ed25519 keypairs across multiple CPU cores and keeps the ones whose
public-key base64 *tail* ends in a word from a word list. There is exactly one
matching pipeline; the only difference between the flags is how the word list is
built (see load_words):

  --word WORD   the word list is just that one word
  --database    the word list is every word in every file under words/

After that the code is identical: a key matches iff its tail is in the list.
Matching is case-insensitive by default; --case-sensitive requires the tail to
match the exact spelling; --case-good accepts only all-lower / all-UPPER /
Titlecase tails. Matched keypairs are written under output/ in OpenSSH format
(output/<word> for --word, output/<n>char/<word> for --database); existing files
are never overwritten -- duplicates get _1, _2, ... suffixes.

Each worker draws one secret base from os.urandom and derives every seed as
sha256(base + counter), so the RNG is never a bottleneck -- the limit is the
ed25519 curve math. On an i5-12600KF throughput peaks around 6 processes.

Usage:
    python mine.py --word dog
    python mine.py --word Dima --case-sensitive
    python mine.py --word cafe --count 3 --procs 6
    python mine.py --database
    python mine.py --database --case-good --max-tries 5000000 --gpu
"""

import argparse
import hashlib
import multiprocessing as mp
import os
import re
import time
from collections import Counter

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

PROGRESS_EVERY = 15.0          # seconds
REPORT_BATCH = 2000           # how often a worker folds its local count into the shared counter
WORDS_DIR = "words"
OUTPUT_DIR = "output"

# Measured on this i5-12600KF (6 P-cores + 4 E-cores): throughput peaks around
# 6 processes and drops if work spills onto the E-cores.
DEFAULT_PROCS = 6
PER_PROC_KPS = 23000
CEILING_KPS = 135000


def human_time(seconds):
    if seconds < 60:
        return f"{seconds:.1f} sec"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} hours"
    return f"{seconds / 86400:.1f} days"


def human_count(n):
    """Compact count: 13442000 -> '13M', 133779 -> '133k'."""
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{int(n / 1e6)}M"
    if n >= 1e3:
        return f"{int(n / 1e3)}k"
    return str(int(n))


def human_rate(n):
    """Like human_count but with 2 decimals at M/B, for keys/sec: '2.45M', '135k'."""
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{int(n / 1e3)}k"
    return str(int(n))


def is_good_case(s):
    """True if the tail is all-lower, all-upper, or Titlecase (1 upper + rest lower)."""
    return s.islower() or s.isupper() or (s[0].isupper() and s[1:].islower())


def is_title_case(s):
    """True if the tail is exactly Titlecase: first char upper, the rest lower."""
    return s[0].isupper() and s[1:].islower()


def accepted_variants(n, case_mode):
    """How many base64 tail spellings of an n-letter word a mode accepts."""
    if case_mode in ("sensitive", "title"):
        return 1            # exactly one spelling (exact case / Titlecase)
    if case_mode == "good":
        return 3            # all-lower, all-upper, Titlecase
    return 2 ** n           # insensitive: every upper/lower combo


def find_match(b64, lengths, words, case_mode):
    """Return (length, raw_tail) of the longest matching tail, or None.

    The whole matching contract: a key matches iff one of its tails is in the
    word list. `lengths` (the distinct word lengths, longest-first) is just the
    set of tail sizes worth testing -- checked longest-first so a longer word
    wins over a shorter one nested inside its tail. Shared verbatim by the CPU
    worker and the GPU host-side re-verification.
    """
    for n in lengths:
        raw = b64[-n:]
        probe = raw if case_mode == "sensitive" else raw.lower()
        if probe in words and not (case_mode == "good" and not is_good_case(raw)) \
                          and not (case_mode == "title" and not is_title_case(raw)):
            return n, raw
    return None


def load_words(mode, word, words_dir, case_mode):
    """The single source of words for both flags (the LOAD_WORDS step).

    --word     -> the list is just the one requested word.
    --database -> every word from every file under words/ (file names ignored;
                  drop in a new *.txt and it's picked up with no code change).

    Words are lowercased unless case_mode is "sensitive" (where the tail must end
    in the exact spelling), matching how find_match builds its probe. A word's
    length comes from the word itself. Returns (words, lengths) where `lengths` is
    the distinct word lengths present, longest-first -- this is the min..max scan
    that tells the miner which tail sizes to test.
    """
    if mode == "word":
        raw = {word}
    else:
        raw = set()
        for entry in sorted(os.listdir(words_dir)):
            path = os.path.join(words_dir, entry)
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as fh:
                raw.update(line.strip() for line in fh if line.strip())
        # Keep only pure ASCII a-z words. Accented letters (José, Müller),
        # apostrophes, hyphens or digits can never appear in a base64 tail -- and
        # an accented byte would overflow the GPU's base-26 bitset -- so drop them.
        raw = {w for w in raw if w.isascii() and w.isalpha()}
    words = {w if case_mode == "sensitive" else w.lower() for w in raw}
    lengths = tuple(sorted({len(w) for w in words}, reverse=True))
    return words, lengths


def worker(mode, word, case_mode, words_dir,
           counter, lock, result_q, stop_event):
    """Generate keys until told to stop; report counts and matches.

    The worker rebuilds the exact same word list via load_words (cheaper than
    pickling a big set to every process), then runs the one matching path.
    case_mode is "insensitive", "sensitive" or "good".
    """
    words, lengths = load_words(mode, word, words_dir, case_mode)

    base = os.urandom(32)
    i = 0
    local = 0
    while not stop_event.is_set():
        seed = hashlib.sha256(base + i.to_bytes(8, "little")).digest()
        i += 1
        priv = Ed25519PrivateKey.from_private_bytes(seed)
        pub_str = priv.public_key().public_bytes(
            serialization.Encoding.OpenSSH,
            serialization.PublicFormat.OpenSSH,
        ).decode("ascii")
        b64 = pub_str.split(" ", 1)[1]
        local += 1

        hit = find_match(b64, lengths, words, case_mode)

        if hit:
            priv_bytes = priv.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.OpenSSH,
                serialization.NoEncryption(),
            )
            result_q.put((priv_bytes, pub_str, hit[0], hit[1]))

        if local >= REPORT_BATCH:
            with lock:
                counter.value += local
            local = 0

    with lock:
        counter.value += local


def match_line(found, raw, length, b64):
    """One-line match report showing the word and the public key's last 10 chars.

    e.g.  [MATCH #18] 'reduce' (6)  ...x9k1reduce
    The tail always ends in the matched word, so you can eyeball the hit without
    opening the .pub file.
    """
    return f"  [MATCH #{found}] '{raw}' ({length})  ...{b64[-10:]}"


def count_existing_per_word(output_dir):
    """Pre-seed the per-word cap from keys saved in earlier runs.

    Walks output_dir for private-key files (skipping .pub), strips any _1/_2
    dedup suffix, and counts them per word keyed case-insensitively -- matching
    how the per-word counter keys live matches. This makes --per-word-count
    top a name up to the cap across runs instead of adding a fresh batch each
    time. A missing output_dir just yields an empty count.
    """
    counts = Counter()
    for root, _dirs, files in os.walk(output_dir):
        for fn in files:
            if fn.endswith(".pub"):
                continue
            base = re.sub(r"_\d+$", "", fn)
            counts[base.lower()] += 1
    return counts


def per_length_breakdown(words, output_dir):
    """Per word-length: how many words exist and how many are already 'found'.

    A word counts as found if at least one private key for it lives under
    output_dir (any /<n>char/ sub-dir), regardless of --per-word-count -- the cap
    only stops *saving more*, this just reports coverage. Reuses
    count_existing_per_word so the keying (lowercased, _N suffix stripped) matches
    how live matches are tallied. Returns a list of (length, total, found, pct)
    sorted shortest-first.
    """
    existing = count_existing_per_word(output_dir)
    by_len = {}
    for w in words:
        n = len(w)
        total, found = by_len.get(n, (0, 0))
        has_key = existing.get(w.lower(), 0) > 0
        by_len[n] = (total + 1, found + (1 if has_key else 0))
    rows = []
    for n in sorted(by_len):
        total, found = by_len[n]
        pct = 100 * found / total if total else 0
        rows.append((n, total, found, pct))
    return rows


def save_keypair(priv_bytes, pub_str, target_dir, name, comment):
    """Write <target_dir>/<name> and <name>.pub. Never overwrites."""
    os.makedirs(target_dir, exist_ok=True)
    base = os.path.join(target_dir, name)
    priv_path, pub_path = base, base + ".pub"
    n = 1
    while os.path.exists(priv_path) or os.path.exists(pub_path):
        priv_path, pub_path = f"{base}_{n}", f"{base}_{n}.pub"
        n += 1

    with open(priv_path, "wb") as fh:
        fh.write(priv_bytes)
    try:
        os.chmod(priv_path, 0o600)
    except OSError:
        pass

    line = pub_str if not comment else f"{pub_str} {comment}"
    with open(pub_path, "w", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return pub_path


def parse_args():
    parser = argparse.ArgumentParser(description="Multiprocess vanity ed25519 SSH key miner.")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--word", help="hunt for ONE specific word at the end of the key")
    grp.add_argument("--database", action="store_true",
                     help="keep any key ending in a word from any file in words/")

    case_grp = parser.add_mutually_exclusive_group()
    case_grp.add_argument("--case-sensitive", action="store_true",
                          help="require exact case (default: case-insensitive)")
    case_grp.add_argument("--case-good", action="store_true",
                          help="accept only pretty case: all-lower, all-UPPER, or Titlecase")
    case_grp.add_argument("--case-title", action="store_true",
                          help="accept only Titlecase tails (first upper, rest lower) -- "
                               "e.g. for a name list. Works on GPU --database.")
    parser.add_argument("--max-tries", type=int, default=None,
                        help="give up after roughly this many keys (default 10M for --word, 1M for --database)")
    parser.add_argument("--count", type=int, default=None,
                        help="stop after this many matches "
                             "(default: 1 for --word, unlimited for --database)")
    parser.add_argument("--per-word-count", type=int, default=None,
                        help="[--database] stop saving a given word once it has this "
                             "many matches (e.g. 2); other words keep going. "
                             "Default: unlimited")
    parser.add_argument("--comment", default="",
                        help="comment appended to the .pub line (default: the matched word)")
    parser.add_argument("--procs", type=int, default=DEFAULT_PROCS,
                        help=f"number of worker processes (default {DEFAULT_PROCS}; sweet spot for this CPU)")
    parser.add_argument("--gpu", action="store_true",
                        help="use the CUDA GPU backend (much faster; needs an NVIDIA GPU + CuPy)")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default=None,
                        help="select backend explicitly (overrides --gpu)")
    parser.add_argument("--device", type=int, default=0,
                        help="[gpu] CUDA device index (default 0)")
    parser.add_argument("--batch", type=int, default=1 << 20,
                        help="[gpu] keys generated per kernel launch (default 1048576)")
    parser.add_argument("--threads-per-block", type=int, default=256,
                        help="[gpu] CUDA threads per block (default 256)")
    return parser.parse_args()


def run_cpu(args, mode, word, case_mode, words_dir, output_dir,
            script_dir, procs, max_tries, target_count, progress_target):
    """Multiprocess CPU backend (the original engine)."""
    counter = mp.Value("L", 0)
    lock = mp.Lock()
    result_q = mp.Queue()
    stop_event = mp.Event()

    workers = [
        mp.Process(target=worker,
                   args=(mode, word, case_mode, words_dir,
                         counter, lock, result_q, stop_event),
                   daemon=True)
        for _ in range(procs)
    ]
    start = time.monotonic()
    for w in workers:
        w.start()

    found = 0
    last_report = start
    # matches saved per word (keyed case-insensitively); pre-seeded from output/
    # so the cap counts keys from earlier runs too.
    per_word = (count_existing_per_word(output_dir)
                if args.per_word_count is not None else Counter())

    def handle(item):
        nonlocal found
        priv_bytes, pub_str, length, tail = item
        if args.per_word_count is not None and per_word[tail.lower()] >= args.per_word_count:
            return  # already saved enough keys for this word -- skip the rest
        if mode == "word":
            target_dir, name = output_dir, args.word
        else:
            target_dir, name = os.path.join(output_dir, f"{length}char"), tail
        save_keypair(priv_bytes, pub_str, target_dir, name, args.comment or tail)
        per_word[tail.lower()] += 1
        found += 1
        b64 = pub_str.split(" ", 1)[1]
        print(match_line(found, tail, length, b64))

    try:
        while True:
            while not result_q.empty():
                handle(result_q.get())
                if target_count is not None and found >= target_count:
                    break

            tries_now = counter.value
            if (target_count is not None and found >= target_count) or tries_now >= max_tries:
                break

            now = time.monotonic()
            if now - last_report >= PROGRESS_EVERY:
                rate = tries_now / (now - start) if now > start else 0
                pct = 100 * tries_now / progress_target if progress_target else 0
                print(f"{human_count(tries_now)} tries, Progress {pct:.0f}%, "
                      f"{human_rate(rate)} keys/sec, hits {found}")
                last_report = now

            time.sleep(0.1)
    finally:
        stop_event.set()
        for w in workers:
            w.join(timeout=2)

    while not result_q.empty():  # drain stragglers
        item = result_q.get()
        if target_count is None or found < target_count:
            handle(item)

    elapsed = time.monotonic() - start
    total = counter.value
    _final_summary(found, total, elapsed)


def run_gpu(engine, args, mode, word, lengths, case_mode, words,
            output_dir, script_dir, max_tries, target_count, progress_target,
            start, warmup):
    """CUDA backend: the kernel filters, the host re-verifies and writes.

    Every counter the GPU flags is recomputed with the `cryptography` library and
    re-checked with find_match before a key is saved (SPEC 5.4), so a kernel bug
    can never produce a wrong key -- only at worst a discarded false positive.
    `warmup` is the (n, counters, lengths) of the offset-0 batch main already ran
    to estimate speed; we process its hits here instead of re-scanning.
    """
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    found = 0
    last_report = start
    # matches saved per word (keyed case-insensitively); pre-seeded from output/
    # so the cap counts keys from earlier runs too.
    per_word = (count_existing_per_word(output_dir)
                if args.per_word_count is not None else Counter())

    def process(counters, hit_lengths):
        nonlocal found
        for c in counters:
            if target_count is not None and found >= target_count:
                return
            seed = engine.seed_for(c)
            priv = Ed25519PrivateKey.from_private_bytes(seed)
            pub_str = priv.public_key().public_bytes(
                serialization.Encoding.OpenSSH,
                serialization.PublicFormat.OpenSSH,
            ).decode("ascii")
            b64 = pub_str.split(" ", 1)[1]
            hit = find_match(b64, lengths, words, case_mode)
            if hit is None:
                continue  # kernel false positive -> host rejects it
            length, raw = hit
            if args.per_word_count is not None and per_word[raw.lower()] >= args.per_word_count:
                continue  # already saved enough keys for this word -- skip the rest
            priv_bytes = priv.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.OpenSSH,
                serialization.NoEncryption(),
            )
            if mode == "word":
                target_dir, name = output_dir, args.word
            else:
                target_dir, name = os.path.join(output_dir, f"{length}char"), raw
            save_keypair(priv_bytes, pub_str, target_dir, name, args.comment or raw)
            per_word[raw.lower()] += 1
            found += 1
            print(match_line(found, raw, length, b64))

    warm_n, wc, wl = warmup
    process(wc, wl)
    offset = warm_n

    while True:
        if target_count is not None and found >= target_count:
            break
        if offset >= max_tries:
            break

        now = time.monotonic()
        if now - last_report >= PROGRESS_EVERY:
            rate = offset / (now - start) if now > start else 0
            pct = 100 * offset / progress_target if progress_target else 0
            print(f"{human_count(offset)} tries, Progress {pct:.0f}%, "
                  f"{human_rate(rate)} keys/sec, hits {found}")
            last_report = now

        n = min(engine.batch, max_tries - offset)
        counters, hit_lengths, _ = engine.run_batch(offset, n)
        process(counters, hit_lengths)
        offset += n

    elapsed = time.monotonic() - start
    _final_summary(found, offset, elapsed)


def _final_summary(found, total, elapsed):
    rate = total / elapsed if elapsed else 0
    if found == 0:
        print(f"\ngave up: no match after ~{total:,} tries, "
              f"{elapsed:.1f}s ({rate:,.0f} keys/sec). Raise --max-tries.")
    else:
        print(f"\ndone: {found} match(es) in ~{total:,} tries, "
              f"{elapsed:.1f}s ({rate:,.0f} keys/sec)")


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    words_dir = os.path.join(script_dir, WORDS_DIR)
    output_dir = os.path.join(script_dir, OUTPUT_DIR)
    procs = max(1, args.procs)
    mode = "database" if args.database else "word"
    case_mode = ("sensitive" if args.case_sensitive else "good" if args.case_good
                 else "title" if args.case_title else "insensitive")
    casemode = {"sensitive": "case-sensitive", "good": "good-case",
                "title": "title-case", "insensitive": "case-insensitive"}[case_mode]
    backend = args.backend or ("gpu" if args.gpu else "cpu")
    gpu = backend == "gpu"
    engine_label = "gpu" if gpu else f"{procs} procs"

    # ---- LOAD_WORDS: one word list, one set of tail lengths, for either flag ----
    word = args.word                                 # None in --database
    words, lengths = load_words(mode, word, words_dir, case_mode)
    if not words:
        raise SystemExit(f"no words to search for (words_dir={words_dir!r})")
    min_len, max_len = lengths[-1], lengths[0]       # the min..max scan

    # stop after --count matches; default 1 for --word, run to the budget otherwise
    target_count = args.count if args.count is not None else (1 if mode == "word" else None)
    max_tries = args.max_tries if args.max_tries is not None else (
        10_000_000 if mode == "word" else 1_000_000)
    progress_target = max_tries                      # Progress% = budget consumed

    # match probability, summed over the list (a single word is just a 1-word list)
    counts = Counter(len(w) for w in words)
    p_match = sum(c * accepted_variants(n, case_mode) / (64 ** n) for n, c in counts.items())
    per_match = 1 / p_match if p_match else float("inf")
    median_tries = 0.6931 / p_match if p_match else float("inf")  # 50%-chance point

    # ---- backend setup + speed estimate ----
    engine = None
    start = None
    warmup = None
    if gpu:
        from gpu_miner import GpuEngine
        engine = GpuEngine(mode, word, case_mode, wordset=words, lengths=lengths,
                           device=args.device,
                           threads_per_block=args.threads_per_block, batch=args.batch)
        start = time.monotonic()                    # warmup batch counts toward elapsed
        warm_n = min(engine.batch, max_tries)
        wc, wl, _ = engine.run_batch(0, warm_n)
        warm_dt = time.monotonic() - start
        est_rate = int(warm_n / warm_dt) if warm_dt > 0 else engine.batch
        warmup = (warm_n, wc, wl)
    else:
        est_rate = min(procs * PER_PROC_KPS, CEILING_KPS)

    # ---- startup block (one format for both flags) ----
    print()  # blank line to separate the run output from the command

    if not gpu:
        print("=" * 70)
        print("!!  WARNING: running on CPU -- this is SUPER SLOW  !!")
        print("!!  Add the  --gpu  parameter to use the CUDA GPU backend         !!")
        print("!!  (needs an NVIDIA GPU + CuPy; orders of magnitude faster).     !!")
        print("=" * 70)
        print()

    desc = f"'{word}'" if mode == "word" else f"dictionary: {len(words):,} words"
    stop = f", stop at {target_count}" if target_count else ""
    print(f"target           {desc}  (lengths {min_len}-{max_len}, {casemode}, {engine_label}{stop})")
    print(f"estimated speed  ~{est_rate:,} keys/sec")
    print(f"match rate       ~1 per {per_match:,.0f} keys  (~{p_match * est_rate:,.0f}/sec)")
    print(f"first match ETA  ~{human_time(median_tries / est_rate)}  (50% chance)")
    print(f"budget           {max_tries:,} tries  (~{human_time(max_tries / est_rate)})")

    # ---- dictionary coverage: words per length + how many already found ----
    if mode == "database":
        rows = per_length_breakdown(words, output_dir)
        all_total = sum(total for _n, total, _f, _p in rows)
        all_found = sum(found for _n, _t, found, _p in rows)
        all_pct = 100 * all_found / all_total if all_total else 0
        print(f"\ndictionary       {all_total:,} words, "
              f"{all_found:,} found ({all_pct:.0f}%)  "
              f"-- 'found' = at least 1 key on disk")
        for n, total, found, pct in rows:
            print(f"  {n:>2}-letter  {total:>7,} words  "
                  f"{found:>7,} found  {pct:5.1f}%")
    print()

    # ---- dispatch ----
    if gpu:
        run_gpu(engine, args, mode, word, lengths, case_mode, words,
                output_dir, script_dir, max_tries, target_count, progress_target,
                start, warmup)
    else:
        run_cpu(args, mode, word, case_mode, words_dir, output_dir,
                script_dir, procs, max_tries, target_count, progress_target)


if __name__ == "__main__":
    main()
