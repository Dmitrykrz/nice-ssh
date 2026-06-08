"""Prepare word lists for the vanity SSH key search.

Reads words.txt, drops any word containing a digit, then writes
words/4char.txt / words/5char.txt / words/6char.txt with the surviving words
grouped by character length. (3-letter words are skipped on purpose -- with
thousands of them, almost every key would match one, so they're pure noise.)
"""

import os
import sys

SOURCE = "words.txt"
WORDS_DIR = "words"
LENGTHS = (4, 5, 6,7)


def has_digit(word: str) -> bool:
    return any(c.isdigit() for c in word)


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    words_dir = os.path.join(script_dir, WORDS_DIR)
    os.makedirs(words_dir, exist_ok=True)

    source = sys.argv[1] if len(sys.argv) > 1 else SOURCE

    buckets = {n: [] for n in LENGTHS}
    total = kept = 0

    with open(os.path.join(script_dir, source), encoding="utf-8", errors="replace") as fh:
        for line in fh:
            word = line.strip()
            if not word:
                continue
            total += 1
            if has_digit(word):
                continue
            kept += 1
            n = len(word)
            if n in buckets:
                buckets[n].append(word)

    for n in LENGTHS:
        out = os.path.join(words_dir, f"{n}char.txt")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(buckets[n]))
            if buckets[n]:
                fh.write("\n")
        print(f"{WORDS_DIR}/{n}char.txt: {len(buckets[n])} words")

    print(f"\nread {total} words, kept {kept} after dropping ones with digits")


if __name__ == "__main__":
    main()
