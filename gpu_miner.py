"""CUDA backend for the vanity ed25519 SSH-key miner.

Wraps the kernel in `ed25519_kernel.cu` (compiled at runtime via CuPy/NVRTC) and
exposes a small `GpuEngine` the host loop in `mine.py` drives batch by batch. The
GPU is used only as a fast filter: it reports the *counters* whose public-key
tail matched, and the host recomputes + re-verifies each one with the
`cryptography` library before anything is written (SPEC section 5.4).

Run `python gpu_miner.py --selftest` to validate the kernel's public keys against
`cryptography` over a few thousand seeds.
"""

import hashlib
import os

import numpy as np

try:
    import cupy as cp
except ImportError as exc:  # pragma: no cover - surfaced to the user by mine.py
    raise ImportError(
        "the --gpu backend needs CuPy. Install it with:\n"
        '    python -m pip install "cupy-cuda13x[ctk]"\n'
        "(use cupy-cuda12x on an older driver)."
    ) from exc

KERNEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ed25519_kernel.cu")

CASE_CODE = {"insensitive": 0, "sensitive": 1, "good": 2, "title": 3}
ALPHABET = 26  # words are pure a-z, so a length-n word indexes into a 26**n bitset
INV_CHUNK = 32  # MUST match #define INV_CHUNK in ed25519_kernel.cu (batch_invert)


def _load_module():
    with open(KERNEL_FILE, encoding="utf-8") as fh:
        src = fh.read()
    # default_half=... not needed; keep options minimal for portability.
    return cp.RawModule(code=src, options=("--std=c++14",))


# edwards25519 parameters (for building the fixed-base window table on the host).
_P = 2 ** 255 - 19
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_BX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
_BY = 46316835694926478169428394003475163141307993866256225615783033603165251855960


def _ed_add(p1, p2):
    """Affine twisted-Edwards (a=-1) point addition mod _P."""
    x1, y1 = p1
    x2, y2 = p2
    xx = x1 * x2 % _P
    yy = y1 * y2 % _P
    dd = _D * xx % _P * yy % _P
    x3 = (x1 * y2 + x2 * y1) * pow((1 + dd) % _P, _P - 2, _P) % _P
    y3 = (yy + xx) * pow((1 - dd) % _P, _P - 2, _P) % _P
    return x3, y3


# ref10 field representation: 10 signed limbs in radix 2**25.5, i.e. limb i holds
# bits [ceil(25.5*i) .. ceil(25.5*(i+1))) -> alternating 26/25-bit limbs.
_FE_BITS = (26, 25, 26, 25, 26, 25, 26, 25, 26, 25)


def _to_fe(v, out, base):
    """Write the canonical (non-negative) ref10 10-limb encoding of v into out."""
    v %= _P
    for i, bits in enumerate(_FE_BITS):
        out[base + i] = v & ((1 << bits) - 1)
        v >>= bits


def build_base_table():
    """Precompute (d * 16**w) * B for w in 0..63, d in 1..15 as affine precomp.

    Layout: 64 windows x 16 digits x 30 i64 = three ref10 field elements per
    entry -- (yplusx = Y+X, yminusx = Y-X, xy2d = 2*d*X*Y) -- exactly the
    `ge_precomp` the kernel's `ge_madd` consumes (Z is implicitly 1). The kernel
    sums one entry per scalar nibble, so s*B costs <=64 mixed additions.
    """
    table = np.zeros(64 * 16 * 30, dtype=np.int64)
    pw = (_BX, _BY)                       # 16**w * B for the current window
    for w in range(64):
        acc = None
        for d in range(1, 16):
            acc = pw if acc is None else _ed_add(acc, pw)
            x, y = acc
            idx = (w * 16 + d) * 30
            _to_fe((y + x) % _P, table, idx)
            _to_fe((y - x) % _P, table, idx + 10)
            _to_fe(2 * _D * x % _P * y % _P, table, idx + 20)
        for _ in range(4):                # advance window base: pw *= 16
            pw = _ed_add(pw, pw)
    return table


def build_bitset(words, n):
    """Pack a set of length-n words into a 26**n-bit membership bitset.

    Membership is case-folded: each letter maps to one of 26 base-26 slots
    (matching the kernel's tail_index), so 'David' and 'david' share an index.
    Case is enforced separately by the kernel's case_mode check, not the bitset.
    26**6 bits is ~38 MB -- trivial on a 12 GB card.
    """
    nbits = ALPHABET ** n
    arr = np.zeros((nbits + 31) // 32, dtype=np.uint32)
    for w in words:
        idx = 0
        for ch in w:
            idx = idx * ALPHABET + (ord(ch.lower()) - 97)
        arr[idx >> 5] |= np.uint32(1 << (idx & 31))
    return arr


class GpuEngine:
    """Generates ed25519 keys in GPU batches and returns matching counters.

    Parameters mirror the miner's matching contract:
      mode       "word" or "database"
      word       target string (word mode)
      case_mode  "insensitive" | "sensitive" | "good" | "title"
      wordset    one flat set of lowercase words (database mode)
      lengths    the word lengths present in `wordset` (database mode)

    Database matching uses a per-length base-26 membership bitset, which costs
    26**n bits: fine up to n=7 (~1 GB) but 26**8 would be ~26 GB, so GPU word
    lengths are capped at GPU_MAX_LEN. Longer words must run on the CPU backend.
    """

    GPU_MAX_LEN = 7

    def __init__(self, mode, word, case_mode, wordset=None, lengths=(),
                 device=0, threads_per_block=256, batch=1 << 20, max_hits=1 << 16):
        self.mode = mode
        self.word = word
        self.case_mode = case_mode
        self.threads_per_block = threads_per_block
        self.batch = batch
        self.max_hits = max_hits

        cp.cuda.Device(device).use()
        self.device = device
        mod = _load_module()
        # Three-phase pipeline: hash+mult -> batched Montgomery inversion -> finish+match.
        self._k_phase1 = mod.get_function("mine_phase1")
        self._k_invert = mod.get_function("batch_invert")
        self._k_phase3 = mod.get_function("mine_phase3")

        # Per-run secret base, exactly like a CPU worker's os.urandom(32).
        self.base = os.urandom(32)
        self._d_base = cp.asarray(np.frombuffer(self.base, dtype=np.uint8))

        # Precomputed fixed-base window table (uploaded once, reused every launch).
        self._d_table = cp.asarray(build_base_table())

        # Word-mode target bytes: raw for sensitive, lowercased otherwise.
        if mode == "word":
            tgt = word if case_mode == "sensitive" else word.lower()
            self._word_len = len(word)
            self._d_target = cp.asarray(np.frombuffer(tgt.encode("latin-1"), dtype=np.uint8))
        else:
            self._word_len = 0
            self._d_target = cp.zeros(1, dtype=np.uint8)

        # Database-mode membership bitsets, one per length actually present in the
        # word list (dummies for the rest). The lengths and the flat word list are
        # handed in by mine.py, which discovers them from whatever files live in
        # words/. `len_mask` tells the kernel which lengths have a real bitset, so
        # absent or out-of-range lengths are never dereferenced.
        self._d_bs = {}
        self.len_mask = 0
        present = set(lengths) if mode == "database" else set()
        for n in sorted(present):
            if n < 4 or n > self.GPU_MAX_LEN:
                raise ValueError(
                    f"GPU backend supports word lengths 4..{self.GPU_MAX_LEN}; got {n}. "
                    f"Raise --min-length, trim the word files, or drop --gpu to use the CPU.")
            words_n = [w for w in (wordset or ()) if len(w) == n]
            self._d_bs[n] = cp.asarray(build_bitset(words_n, n))
            self.len_mask |= (1 << n)
        for n in range(4, self.GPU_MAX_LEN + 1):       # dummies for unused lengths
            self._d_bs.setdefault(n, cp.zeros(1, dtype=np.uint32))
        self.min_len = min(present) if present else 0
        self.max_len = max(present) if present else 0

        # Reusable device output buffers.
        self._d_hit_ctr = cp.zeros(max_hits, dtype=np.uint64)
        self._d_hit_len = cp.zeros(max_hits, dtype=np.int32)
        self._d_hit_count = cp.zeros(1, dtype=np.int32)

        # Scratch for the batched-inversion pipeline: one ref10 field element
        # (10 int32 limbs) per key for each of the projective X, Y, Z. ~120 B/key,
        # i.e. ~120 MB at the default 1M batch -- trivial on a 12 GB card. Phase 2
        # overwrites gZ in place with 1/Z.
        self._d_gX = cp.zeros(self.batch * 10, dtype=np.int32)
        self._d_gY = cp.zeros(self.batch * 10, dtype=np.int32)
        self._d_gZ = cp.zeros(self.batch * 10, dtype=np.int32)

    def run_batch(self, offset, n=None):
        """Run one batch of `n` attempts starting at counter `offset`.

        Returns (counters, lengths, total_hits) as numpy arrays/int. `total_hits`
        may exceed len(counters) if the batch overflowed the hit buffer (rare;
        the host just processes what it got).
        """
        n = n if n is not None else self.batch
        self._d_hit_count.fill(0)
        tpb = self.threads_per_block
        blocks = (n + tpb - 1) // tpb

        # Phase 1: hash -> clamp -> fixed-base mult; stash projective (X, Y, Z).
        self._k_phase1(
            (blocks,), (tpb,),
            (self._d_base, np.uint64(offset), np.uint64(n),
             self._d_gX, self._d_gY, self._d_gZ, self._d_table),
        )
        # Phase 2: one fe_invert per INV_CHUNK keys (Montgomery's trick), in place.
        inv_threads = (n + INV_CHUNK - 1) // INV_CHUNK
        itpb = 128
        inv_blocks = (inv_threads + itpb - 1) // itpb
        self._k_invert((inv_blocks,), (itpb,), (self._d_gZ, np.uint64(n)))
        # Phase 3: finish y = Y*Z^-1, pack, base64 tail, match.
        self._k_phase3(
            (blocks,), (tpb,),
            (self._d_gX, self._d_gY, self._d_gZ,
             np.uint64(offset), np.uint64(n),
             np.int32(0 if self.mode == "word" else 1),
             np.int32(CASE_CODE[self.case_mode]),
             self._d_target, np.int32(self._word_len),
             self._d_bs[4], self._d_bs[5], self._d_bs[6], self._d_bs[7],
             np.int32(self.min_len), np.int32(self.max_len), np.int32(self.len_mask),
             self._d_hit_ctr, self._d_hit_len, self._d_hit_count,
             np.int32(self.max_hits)),
        )
        cp.cuda.runtime.deviceSynchronize()
        total = int(self._d_hit_count[0])
        k = min(total, self.max_hits)
        counters = cp.asnumpy(self._d_hit_ctr[:k])
        lengths = cp.asnumpy(self._d_hit_len[:k])
        return counters, lengths, total

    def seed_for(self, counter):
        """Reproduce the seed for a counter so the host can rebuild the key."""
        return hashlib.sha256(self.base + int(counter).to_bytes(8, "little")).digest()


# ---------------------------------------------------------------------------
# self-test: validate kernel public keys against the cryptography library
# ---------------------------------------------------------------------------
def selftest(count=4096, device=0):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    print(f"selftest: comparing {count} GPU public keys against cryptography ...")
    cp.cuda.Device(device).use()

    base = os.urandom(32)
    d_base = cp.asarray(np.frombuffer(base, dtype=np.uint8))

    # Dedicated keygen kernel that dumps each thread's 32-byte pubkey, reusing the
    # exact device functions the miner relies on, so we validate the real path.
    src = open(KERNEL_FILE, encoding="utf-8").read() + r"""
extern "C" __global__ void keygen_dump(
    const unsigned char* __restrict__ base, unsigned long long offset,
    unsigned long long ntotal, unsigned char* __restrict__ out,
    const long long* __restrict__ table)
{
  unsigned long long gid = (unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
  if(gid>=ntotal) return;
  unsigned long long counter=offset+gid;
  unsigned char msg[40];
  for(int i=0;i<32;i++) msg[i]=base[i];
  for(int i=0;i<8;i++) msg[32+i]=(counter>>(8*i))&0xff;
  unsigned char seed[32]; sha256_40(msg,seed);
  unsigned char h[64]; sha512_32(seed,h);
  unsigned char a[32]; for(int i=0;i<32;i++) a[i]=h[i];
  a[0]&=248; a[31]&=127; a[31]|=64;
  unsigned char pk[32]; scalarbase_pack(pk,a,table);
  for(int i=0;i<32;i++) out[gid*32+i]=pk[i];
}
"""
    dump = cp.RawModule(code=src, options=("--std=c++14",)).get_function("keygen_dump")
    d_table = cp.asarray(build_base_table())
    out = cp.zeros(count * 32, dtype=np.uint8)
    tpb = 256
    blocks = (count + tpb - 1) // tpb
    dump((blocks,), (tpb,), (d_base, np.uint64(0), np.uint64(count), out, d_table))
    cp.cuda.runtime.deviceSynchronize()
    gpu_pubs = cp.asnumpy(out).reshape(count, 32)

    bad = 0
    for i in range(count):
        seed = hashlib.sha256(base + i.to_bytes(8, "little")).digest()
        priv = Ed25519PrivateKey.from_private_bytes(seed)
        ref = priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        if bytes(gpu_pubs[i]) != ref:
            bad += 1
            if bad <= 3:
                print(f"  MISMATCH at {i}: gpu={bytes(gpu_pubs[i]).hex()} ref={ref.hex()}")
    if bad == 0:
        print(f"selftest PASSED: all {count} GPU public keys match cryptography.")
    else:
        print(f"selftest FAILED: {bad}/{count} mismatches.")
    return bad == 0


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        ok = selftest()
        sys.exit(0 if ok else 1)
    print("usage: python gpu_miner.py --selftest")
