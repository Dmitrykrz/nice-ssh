// CUDA ed25519 vanity SSH-key miner kernel.
//
// Per attempt i (counter = offset + i):
//   seed   = SHA-256(base[32] || counter_le64)          (matches mine.py's CPU scheme)
//   h      = SHA-512(seed); a = h[0:32]; clamp(a)
//   A      = a * B   (fixed-base scalar mult on edwards25519)
//   pubkey = pack(A)                                     (== cryptography raw public bytes)
//   tail   = base64(last 6 pubkey bytes) -> last 8 chars of the 68-char OpenSSH blob
//   match the requested mode/length; on a hit, push (counter, length) to a buffer.
//
// FIELD ARITHMETIC: this kernel uses the ref10 (SUPERCOP) representation -- a
// field element is 10 signed 32-bit limbs in radix 2^25.5 (alternating 26/25
// bits). `fe_mul` is ~100 limb-multiplies accumulating in int64 (no __int128, so
// it builds under Windows NVRTC), versus TweetNaCl's 256. The point math uses
// ref10 extended coordinates with `ge_madd` mixed addition (the window table
// stores affine precomp points, Z=1). This is a vanity grinder, so the
// data-dependent table indexing is fine and much faster than a constant-time
// ladder. Every hit is re-verified host-side with the `cryptography` library, and
// `python gpu_miner.py --selftest` validates the kernel pubkeys directly.

typedef unsigned char       u8;
typedef unsigned int        u32;
typedef unsigned long long  u64;
typedef long long           i64;

// ----------------------------------------------------------------------------
// SHA-256  (single 64-byte block; message is always 40 bytes: base||counter)
// A 16-word sliding schedule replaces the old w[64] to shrink the local-memory
// footprint (relieves the same spill pressure that throttles occupancy).
// ----------------------------------------------------------------------------
__device__ __constant__ u32 K256[64] = {
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

__device__ __forceinline__ u32 rotr32(u32 x, int n){ return (x >> n) | (x << (32 - n)); }

__device__ void sha256_40(const u8* m, u8* out){
  u8 blk[64];
  #pragma unroll
  for(int i=0;i<40;i++) blk[i]=m[i];
  blk[40]=0x80;
  #pragma unroll
  for(int i=41;i<64;i++) blk[i]=0;
  // bit length = 40*8 = 320 = 0x140, big-endian in bytes [56..63]
  blk[62]=0x01; blk[63]=0x40;

  u32 w[16];
  #pragma unroll
  for(int i=0;i<16;i++)
    w[i]=((u32)blk[i*4]<<24)|((u32)blk[i*4+1]<<16)|((u32)blk[i*4+2]<<8)|((u32)blk[i*4+3]);

  u32 a=0x6a09e667,b=0xbb67ae85,c=0x3c6ef372,d=0xa54ff53a,
      e=0x510e527f,f=0x9b05688c,g=0x1f83d9ab,h=0x5be0cd19;
  for(int i=0;i<64;i++){
    u32 wi;
    if(i<16){
      wi = w[i];
    } else {                                   // w[i] = w[i-16] + s0(w[i-15]) + w[i-7] + s1(w[i-2])
      u32 x15 = w[(i+1)&15];                    // w[i-15]
      u32 x2  = w[(i+14)&15];                   // w[i-2]
      u32 s0=rotr32(x15,7)^rotr32(x15,18)^(x15>>3);
      u32 s1=rotr32(x2,17)^rotr32(x2,19)^(x2>>10);
      wi = w[i&15] + s0 + w[(i+9)&15] + s1;     // w[i-16] + ... + w[i-7] + ...
      w[i&15] = wi;
    }
    u32 S1=rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
    u32 ch=(e&f)^((~e)&g);
    u32 t1=h+S1+ch+K256[i]+wi;
    u32 S0=rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
    u32 maj=(a&b)^(a&c)^(b&c);
    u32 t2=S0+maj;
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  u32 H[8]={0x6a09e667+a,0xbb67ae85+b,0x3c6ef372+c,0xa54ff53a+d,
            0x510e527f+e,0x9b05688c+f,0x1f83d9ab+g,0x5be0cd19+h};
  #pragma unroll
  for(int i=0;i<8;i++){ out[i*4]=H[i]>>24; out[i*4+1]=H[i]>>16; out[i*4+2]=H[i]>>8; out[i*4+3]=H[i]; }
}

// ----------------------------------------------------------------------------
// SHA-512  (single 128-byte block; message is always the 32-byte seed)
// 16-word sliding schedule, same idea as SHA-256 above.
// ----------------------------------------------------------------------------
__device__ __constant__ u64 K512[80] = {
  0x428a2f98d728ae22ULL,0x7137449123ef65cdULL,0xb5c0fbcfec4d3b2fULL,0xe9b5dba58189dbbcULL,
  0x3956c25bf348b538ULL,0x59f111f1b605d019ULL,0x923f82a4af194f9bULL,0xab1c5ed5da6d8118ULL,
  0xd807aa98a3030242ULL,0x12835b0145706fbeULL,0x243185be4ee4b28cULL,0x550c7dc3d5ffb4e2ULL,
  0x72be5d74f27b896fULL,0x80deb1fe3b1696b1ULL,0x9bdc06a725c71235ULL,0xc19bf174cf692694ULL,
  0xe49b69c19ef14ad2ULL,0xefbe4786384f25e3ULL,0x0fc19dc68b8cd5b5ULL,0x240ca1cc77ac9c65ULL,
  0x2de92c6f592b0275ULL,0x4a7484aa6ea6e483ULL,0x5cb0a9dcbd41fbd4ULL,0x76f988da831153b5ULL,
  0x983e5152ee66dfabULL,0xa831c66d2db43210ULL,0xb00327c898fb213fULL,0xbf597fc7beef0ee4ULL,
  0xc6e00bf33da88fc2ULL,0xd5a79147930aa725ULL,0x06ca6351e003826fULL,0x142929670a0e6e70ULL,
  0x27b70a8546d22ffcULL,0x2e1b21385c26c926ULL,0x4d2c6dfc5ac42aedULL,0x53380d139d95b3dfULL,
  0x650a73548baf63deULL,0x766a0abb3c77b2a8ULL,0x81c2c92e47edaee6ULL,0x92722c851482353bULL,
  0xa2bfe8a14cf10364ULL,0xa81a664bbc423001ULL,0xc24b8b70d0f89791ULL,0xc76c51a30654be30ULL,
  0xd192e819d6ef5218ULL,0xd69906245565a910ULL,0xf40e35855771202aULL,0x106aa07032bbd1b8ULL,
  0x19a4c116b8d2d0c8ULL,0x1e376c085141ab53ULL,0x2748774cdf8eeb99ULL,0x34b0bcb5e19b48a8ULL,
  0x391c0cb3c5c95a63ULL,0x4ed8aa4ae3418acbULL,0x5b9cca4f7763e373ULL,0x682e6ff3d6b2b8a3ULL,
  0x748f82ee5defb2fcULL,0x78a5636f43172f60ULL,0x84c87814a1f0ab72ULL,0x8cc702081a6439ecULL,
  0x90befffa23631e28ULL,0xa4506cebde82bde9ULL,0xbef9a3f7b2c67915ULL,0xc67178f2e372532bULL,
  0xca273eceea26619cULL,0xd186b8c721c0c207ULL,0xeada7dd6cde0eb1eULL,0xf57d4f7fee6ed178ULL,
  0x06f067aa72176fbaULL,0x0a637dc5a2c898a6ULL,0x113f9804bef90daeULL,0x1b710b35131c471bULL,
  0x28db77f523047d84ULL,0x32caab7b40c72493ULL,0x3c9ebe0a15c9bebcULL,0x431d67c49c100d4cULL,
  0x4cc5d4becb3e42b6ULL,0x597f299cfc657e2aULL,0x5fcb6fab3ad6faecULL,0x6c44198c4a475817ULL
};

__device__ __forceinline__ u64 rotr64(u64 x, int n){ return (x >> n) | (x << (64 - n)); }

// out must hold 64 bytes; callers only read the first 32 (= ed25519 scalar source).
__device__ void sha512_32(const u8* m, u8* out){
  u8 blk[128];
  #pragma unroll
  for(int i=0;i<32;i++) blk[i]=m[i];
  blk[32]=0x80;
  #pragma unroll
  for(int i=33;i<128;i++) blk[i]=0;
  // bit length = 32*8 = 256 = 0x100, big-endian in bytes [112..127]
  blk[126]=0x01; blk[127]=0x00;

  u64 w[16];
  #pragma unroll
  for(int i=0;i<16;i++){
    u64 v=0;
    #pragma unroll
    for(int j=0;j<8;j++) v=(v<<8)|blk[i*8+j];
    w[i]=v;
  }
  u64 a=0x6a09e667f3bcc908ULL,b=0xbb67ae8584caa73bULL,c=0x3c6ef372fe94f82bULL,d=0xa54ff53a5f1d36f1ULL,
      e=0x510e527fade682d1ULL,f=0x9b05688c2b3e6c1fULL,g=0x1f83d9abfb41bd6bULL,h=0x5be0cd19137e2179ULL;
  for(int i=0;i<80;i++){
    u64 wi;
    if(i<16){
      wi = w[i];
    } else {
      u64 x15 = w[(i+1)&15];                    // w[i-15]
      u64 x2  = w[(i+14)&15];                   // w[i-2]
      u64 s0=rotr64(x15,1)^rotr64(x15,8)^(x15>>7);
      u64 s1=rotr64(x2,19)^rotr64(x2,61)^(x2>>6);
      wi = w[i&15] + s0 + w[(i+9)&15] + s1;
      w[i&15] = wi;
    }
    u64 S1=rotr64(e,14)^rotr64(e,18)^rotr64(e,41);
    u64 ch=(e&f)^((~e)&g);
    u64 t1=h+S1+ch+K512[i]+wi;
    u64 S0=rotr64(a,28)^rotr64(a,34)^rotr64(a,39);
    u64 maj=(a&b)^(a&c)^(b&c);
    u64 t2=S0+maj;
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  u64 H[8]={0x6a09e667f3bcc908ULL+a,0xbb67ae8584caa73bULL+b,0x3c6ef372fe94f82bULL+c,0xa54ff53a5f1d36f1ULL+d,
            0x510e527fade682d1ULL+e,0x9b05688c2b3e6c1fULL+f,0x1f83d9abfb41bd6bULL+g,0x5be0cd19137e2179ULL+h};
  #pragma unroll
  for(int i=0;i<8;i++)
    #pragma unroll
    for(int j=0;j<8;j++) out[i*8+j]=(H[i]>>(56-8*j))&0xff;
}

// ----------------------------------------------------------------------------
// edwards25519 field arithmetic -- ref10 representation (10 signed 32-bit limbs,
// radix 2^25.5).  fe[i] holds the coefficient of 2^ceil(25.5*i):
//   h = h0 + 2^26 h1 + 2^51 h2 + 2^77 h3 + ... + 2^230 h9
// All routines are a direct port of the public-domain SUPERCOP ref10 code.
// ----------------------------------------------------------------------------
typedef int fe[10];

__device__ __forceinline__ void fe_0(fe h){ for(int i=0;i<10;i++) h[i]=0; }
__device__ __forceinline__ void fe_1(fe h){ h[0]=1; for(int i=1;i<10;i++) h[i]=0; }
__device__ __forceinline__ void fe_copy(fe h, const fe f){
  #pragma unroll
  for(int i=0;i<10;i++) h[i]=f[i];
}
// Load/store a field element from a flat int32 global array (10 limbs/element).
// Used by the batched-inversion pipeline to stash projective coords between kernels.
__device__ __forceinline__ void fe_load(fe h, const int* __restrict__ p){
  #pragma unroll
  for(int i=0;i<10;i++) h[i]=p[i];
}
__device__ __forceinline__ void fe_store(int* __restrict__ p, const fe h){
  #pragma unroll
  for(int i=0;i<10;i++) p[i]=h[i];
}
__device__ __forceinline__ void fe_add(fe h, const fe f, const fe g){
  #pragma unroll
  for(int i=0;i<10;i++) h[i]=f[i]+g[i];
}
__device__ __forceinline__ void fe_sub(fe h, const fe f, const fe g){
  #pragma unroll
  for(int i=0;i<10;i++) h[i]=f[i]-g[i];
}

// Shared reduction tail for fe_mul / fe_sq: reduce h0..h9 (int64) into o (fe).
// Uses centered carries so reduced even limbs stay < 2^25, odd limbs < 2^24 --
// which is exactly what keeps the *19 fold inside int32 at the next multiply.
#define FE_CARRY_REDUCE(o)                                                      \
  do {                                                                          \
    i64 c0=(h0+(i64)(1<<25))>>26; h1+=c0; h0-=c0<<26;                           \
    i64 c4=(h4+(i64)(1<<25))>>26; h5+=c4; h4-=c4<<26;                           \
    i64 c1=(h1+(i64)(1<<24))>>25; h2+=c1; h1-=c1<<25;                           \
    i64 c5=(h5+(i64)(1<<24))>>25; h6+=c5; h5-=c5<<25;                           \
    i64 c2=(h2+(i64)(1<<25))>>26; h3+=c2; h2-=c2<<26;                           \
    i64 c6=(h6+(i64)(1<<25))>>26; h7+=c6; h6-=c6<<26;                           \
    i64 c3=(h3+(i64)(1<<24))>>25; h4+=c3; h3-=c3<<25;                           \
    i64 c7=(h7+(i64)(1<<24))>>25; h8+=c7; h7-=c7<<25;                           \
    i64 c4b=(h4+(i64)(1<<25))>>26; h5+=c4b; h4-=c4b<<26;                         \
    i64 c8=(h8+(i64)(1<<25))>>26; h9+=c8; h8-=c8<<26;                           \
    i64 c9=(h9+(i64)(1<<24))>>25; h0+=c9*19; h9-=c9<<25;                        \
    i64 c0b=(h0+(i64)(1<<25))>>26; h1+=c0b; h0-=c0b<<26;                         \
    (o)[0]=(int)h0;(o)[1]=(int)h1;(o)[2]=(int)h2;(o)[3]=(int)h3;(o)[4]=(int)h4; \
    (o)[5]=(int)h5;(o)[6]=(int)h6;(o)[7]=(int)h7;(o)[8]=(int)h8;(o)[9]=(int)h9; \
  } while(0)

__device__ void fe_mul(fe o, const fe f, const fe g){
  int f0=f[0],f1=f[1],f2=f[2],f3=f[3],f4=f[4],f5=f[5],f6=f[6],f7=f[7],f8=f[8],f9=f[9];
  int g0=g[0],g1=g[1],g2=g[2],g3=g[3],g4=g[4],g5=g[5],g6=g[6],g7=g[7],g8=g[8],g9=g[9];
  int g1_19=19*g1, g2_19=19*g2, g3_19=19*g3, g4_19=19*g4, g5_19=19*g5,
      g6_19=19*g6, g7_19=19*g7, g8_19=19*g8, g9_19=19*g9;
  int f1_2=2*f1, f3_2=2*f3, f5_2=2*f5, f7_2=2*f7, f9_2=2*f9;

  i64 f0g0=f0*(i64)g0, f0g1=f0*(i64)g1, f0g2=f0*(i64)g2, f0g3=f0*(i64)g3, f0g4=f0*(i64)g4,
      f0g5=f0*(i64)g5, f0g6=f0*(i64)g6, f0g7=f0*(i64)g7, f0g8=f0*(i64)g8, f0g9=f0*(i64)g9;
  i64 f1g0=f1*(i64)g0, f1g1_2=f1_2*(i64)g1, f1g2=f1*(i64)g2, f1g3_2=f1_2*(i64)g3, f1g4=f1*(i64)g4,
      f1g5_2=f1_2*(i64)g5, f1g6=f1*(i64)g6, f1g7_2=f1_2*(i64)g7, f1g8=f1*(i64)g8, f1g9_38=f1_2*(i64)g9_19;
  i64 f2g0=f2*(i64)g0, f2g1=f2*(i64)g1, f2g2=f2*(i64)g2, f2g3=f2*(i64)g3, f2g4=f2*(i64)g4,
      f2g5=f2*(i64)g5, f2g6=f2*(i64)g6, f2g7=f2*(i64)g7, f2g8_19=f2*(i64)g8_19, f2g9_19=f2*(i64)g9_19;
  i64 f3g0=f3*(i64)g0, f3g1_2=f3_2*(i64)g1, f3g2=f3*(i64)g2, f3g3_2=f3_2*(i64)g3, f3g4=f3*(i64)g4,
      f3g5_2=f3_2*(i64)g5, f3g6=f3*(i64)g6, f3g7_38=f3_2*(i64)g7_19, f3g8_19=f3*(i64)g8_19, f3g9_38=f3_2*(i64)g9_19;
  i64 f4g0=f4*(i64)g0, f4g1=f4*(i64)g1, f4g2=f4*(i64)g2, f4g3=f4*(i64)g3, f4g4=f4*(i64)g4,
      f4g5=f4*(i64)g5, f4g6_19=f4*(i64)g6_19, f4g7_19=f4*(i64)g7_19, f4g8_19=f4*(i64)g8_19, f4g9_19=f4*(i64)g9_19;
  i64 f5g0=f5*(i64)g0, f5g1_2=f5_2*(i64)g1, f5g2=f5*(i64)g2, f5g3_2=f5_2*(i64)g3, f5g4=f5*(i64)g4,
      f5g5_38=f5_2*(i64)g5_19, f5g6_19=f5*(i64)g6_19, f5g7_38=f5_2*(i64)g7_19, f5g8_19=f5*(i64)g8_19, f5g9_38=f5_2*(i64)g9_19;
  i64 f6g0=f6*(i64)g0, f6g1=f6*(i64)g1, f6g2=f6*(i64)g2, f6g3=f6*(i64)g3, f6g4_19=f6*(i64)g4_19,
      f6g5_19=f6*(i64)g5_19, f6g6_19=f6*(i64)g6_19, f6g7_19=f6*(i64)g7_19, f6g8_19=f6*(i64)g8_19, f6g9_19=f6*(i64)g9_19;
  i64 f7g0=f7*(i64)g0, f7g1_2=f7_2*(i64)g1, f7g2=f7*(i64)g2, f7g3_38=f7_2*(i64)g3_19, f7g4_19=f7*(i64)g4_19,
      f7g5_38=f7_2*(i64)g5_19, f7g6_19=f7*(i64)g6_19, f7g7_38=f7_2*(i64)g7_19, f7g8_19=f7*(i64)g8_19, f7g9_38=f7_2*(i64)g9_19;
  i64 f8g0=f8*(i64)g0, f8g1=f8*(i64)g1, f8g2_19=f8*(i64)g2_19, f8g3_19=f8*(i64)g3_19, f8g4_19=f8*(i64)g4_19,
      f8g5_19=f8*(i64)g5_19, f8g6_19=f8*(i64)g6_19, f8g7_19=f8*(i64)g7_19, f8g8_19=f8*(i64)g8_19, f8g9_19=f8*(i64)g9_19;
  i64 f9g0=f9*(i64)g0, f9g1_38=f9_2*(i64)g1_19, f9g2_19=f9*(i64)g2_19, f9g3_38=f9_2*(i64)g3_19, f9g4_19=f9*(i64)g4_19,
      f9g5_38=f9_2*(i64)g5_19, f9g6_19=f9*(i64)g6_19, f9g7_38=f9_2*(i64)g7_19, f9g8_19=f9*(i64)g8_19, f9g9_38=f9_2*(i64)g9_19;

  i64 h0=f0g0+f1g9_38+f2g8_19+f3g7_38+f4g6_19+f5g5_38+f6g4_19+f7g3_38+f8g2_19+f9g1_38;
  i64 h1=f0g1+f1g0   +f2g9_19+f3g8_19+f4g7_19+f5g6_19+f6g5_19+f7g4_19+f8g3_19+f9g2_19;
  i64 h2=f0g2+f1g1_2 +f2g0   +f3g9_38+f4g8_19+f5g7_38+f6g6_19+f7g5_38+f8g4_19+f9g3_38;
  i64 h3=f0g3+f1g2   +f2g1   +f3g0   +f4g9_19+f5g8_19+f6g7_19+f7g6_19+f8g5_19+f9g4_19;
  i64 h4=f0g4+f1g3_2 +f2g2   +f3g1_2 +f4g0   +f5g9_38+f6g8_19+f7g7_38+f8g6_19+f9g5_38;
  i64 h5=f0g5+f1g4   +f2g3   +f3g2   +f4g1   +f5g0   +f6g9_19+f7g8_19+f8g7_19+f9g6_19;
  i64 h6=f0g6+f1g5_2 +f2g4   +f3g3_2 +f4g2   +f5g1_2 +f6g0   +f7g9_38+f8g8_19+f9g7_38;
  i64 h7=f0g7+f1g6   +f2g5   +f3g4   +f4g3   +f5g2   +f6g1   +f7g0   +f8g9_19+f9g8_19;
  i64 h8=f0g8+f1g7_2 +f2g6   +f3g5_2 +f4g4   +f5g3_2 +f6g2   +f7g1_2 +f8g0   +f9g9_38;
  i64 h9=f0g9+f1g8   +f2g7   +f3g6   +f4g5   +f5g4   +f6g3   +f7g2   +f8g1   +f9g0;

  FE_CARRY_REDUCE(o);
}

__device__ void fe_sq(fe o, const fe f){
  int f0=f[0],f1=f[1],f2=f[2],f3=f[3],f4=f[4],f5=f[5],f6=f[6],f7=f[7],f8=f[8],f9=f[9];
  int f0_2=2*f0, f1_2=2*f1, f2_2=2*f2, f3_2=2*f3, f4_2=2*f4, f5_2=2*f5, f6_2=2*f6, f7_2=2*f7;
  int f5_38=38*f5, f6_19=19*f6, f7_38=38*f7, f8_19=19*f8, f9_38=38*f9;

  i64 f0f0=f0*(i64)f0, f0f1_2=f0_2*(i64)f1, f0f2_2=f0_2*(i64)f2, f0f3_2=f0_2*(i64)f3, f0f4_2=f0_2*(i64)f4,
      f0f5_2=f0_2*(i64)f5, f0f6_2=f0_2*(i64)f6, f0f7_2=f0_2*(i64)f7, f0f8_2=f0_2*(i64)f8, f0f9_2=f0_2*(i64)f9;
  i64 f1f1_2=f1_2*(i64)f1, f1f2_2=f1_2*(i64)f2, f1f3_4=f1_2*(i64)f3_2, f1f4_2=f1_2*(i64)f4, f1f5_4=f1_2*(i64)f5_2,
      f1f6_2=f1_2*(i64)f6, f1f7_4=f1_2*(i64)f7_2, f1f8_2=f1_2*(i64)f8, f1f9_76=f1_2*(i64)f9_38;
  i64 f2f2=f2*(i64)f2, f2f3_2=f2_2*(i64)f3, f2f4_2=f2_2*(i64)f4, f2f5_2=f2_2*(i64)f5, f2f6_2=f2_2*(i64)f6,
      f2f7_2=f2_2*(i64)f7, f2f8_38=f2_2*(i64)f8_19, f2f9_38=f2*(i64)f9_38;
  i64 f3f3_2=f3_2*(i64)f3, f3f4_2=f3_2*(i64)f4, f3f5_4=f3_2*(i64)f5_2, f3f6_2=f3_2*(i64)f6,
      f3f7_76=f3_2*(i64)f7_38, f3f8_38=f3_2*(i64)f8_19, f3f9_76=f3_2*(i64)f9_38;
  i64 f4f4=f4*(i64)f4, f4f5_2=f4_2*(i64)f5, f4f6_38=f4_2*(i64)f6_19, f4f7_38=f4*(i64)f7_38,
      f4f8_38=f4_2*(i64)f8_19, f4f9_38=f4*(i64)f9_38;
  i64 f5f5_38=f5*(i64)f5_38, f5f6_38=f5_2*(i64)f6_19, f5f7_76=f5_2*(i64)f7_38, f5f8_38=f5_2*(i64)f8_19, f5f9_76=f5_2*(i64)f9_38;
  i64 f6f6_19=f6*(i64)f6_19, f6f7_38=f6*(i64)f7_38, f6f8_38=f6_2*(i64)f8_19, f6f9_38=f6*(i64)f9_38;
  i64 f7f7_38=f7*(i64)f7_38, f7f8_38=f7_2*(i64)f8_19, f7f9_76=f7_2*(i64)f9_38;
  i64 f8f8_19=f8*(i64)f8_19, f8f9_38=f8*(i64)f9_38;
  i64 f9f9_38=f9*(i64)f9_38;

  i64 h0=f0f0  +f1f9_76+f2f8_38+f3f7_76+f4f6_38+f5f5_38;
  i64 h1=f0f1_2+f2f9_38+f3f8_38+f4f7_38+f5f6_38;
  i64 h2=f0f2_2+f1f1_2 +f3f9_76+f4f8_38+f5f7_76+f6f6_19;
  i64 h3=f0f3_2+f1f2_2 +f4f9_38+f5f8_38+f6f7_38;
  i64 h4=f0f4_2+f1f3_4 +f2f2   +f5f9_76+f6f8_38+f7f7_38;
  i64 h5=f0f5_2+f1f4_2 +f2f3_2 +f6f9_38+f7f8_38;
  i64 h6=f0f6_2+f1f5_4 +f2f4_2 +f3f3_2 +f7f9_76+f8f8_19;
  i64 h7=f0f7_2+f1f6_2 +f2f5_2 +f3f4_2 +f8f9_38;
  i64 h8=f0f8_2+f1f7_4 +f2f6_2 +f3f5_4 +f4f4   +f9f9_38;
  i64 h9=f0f9_2+f1f8_2 +f2f7_2 +f3f6_2 +f4f5_2;

  FE_CARRY_REDUCE(o);
}

// 1/z via Fermat (z^(p-2)); the ref10 addition chain (254 sq + 11 mul).
__device__ void fe_invert(fe out, const fe z){
  fe t0,t1,t2,t3;
  int i;
  fe_sq(t0,z);
  fe_sq(t1,t0); fe_sq(t1,t1);
  fe_mul(t1,z,t1);
  fe_mul(t0,t0,t1);
  fe_sq(t2,t0);
  fe_mul(t1,t1,t2);
  fe_sq(t2,t1);
  for(i=1;i<5;++i) fe_sq(t2,t2);
  fe_mul(t1,t2,t1);
  fe_sq(t2,t1);
  for(i=1;i<10;++i) fe_sq(t2,t2);
  fe_mul(t2,t2,t1);
  fe_sq(t3,t2);
  for(i=1;i<20;++i) fe_sq(t3,t3);
  fe_mul(t2,t3,t2);
  fe_sq(t2,t2);
  for(i=1;i<10;++i) fe_sq(t2,t2);
  fe_mul(t1,t2,t1);
  fe_sq(t2,t1);
  for(i=1;i<50;++i) fe_sq(t2,t2);
  fe_mul(t2,t2,t1);
  fe_sq(t3,t2);
  for(i=1;i<100;++i) fe_sq(t3,t3);
  fe_mul(t2,t3,t2);
  fe_sq(t2,t2);
  for(i=1;i<50;++i) fe_sq(t2,t2);
  fe_mul(t1,t2,t1);
  fe_sq(t1,t1);
  for(i=1;i<5;++i) fe_sq(t1,t1);
  fe_mul(out,t1,t0);
}

// Canonical little-endian 32-byte encoding (ref10 fe_tobytes).
__device__ void fe_tobytes(u8* s, const fe hin){
  int h0=hin[0],h1=hin[1],h2=hin[2],h3=hin[3],h4=hin[4],
      h5=hin[5],h6=hin[6],h7=hin[7],h8=hin[8],h9=hin[9];
  int q;
  q=(19*h9+(((int)1)<<24))>>25;
  q=(h0+q)>>26; q=(h1+q)>>25; q=(h2+q)>>26; q=(h3+q)>>25; q=(h4+q)>>26;
  q=(h5+q)>>25; q=(h6+q)>>26; q=(h7+q)>>25; q=(h8+q)>>26; q=(h9+q)>>25;
  h0+=19*q;
  int c0=h0>>26; h1+=c0; h0-=c0<<26;
  int c1=h1>>25; h2+=c1; h1-=c1<<25;
  int c2=h2>>26; h3+=c2; h2-=c2<<26;
  int c3=h3>>25; h4+=c3; h3-=c3<<25;
  int c4=h4>>26; h5+=c4; h4-=c4<<26;
  int c5=h5>>25; h6+=c5; h5-=c5<<25;
  int c6=h6>>26; h7+=c6; h6-=c6<<26;
  int c7=h7>>25; h8+=c7; h7-=c7<<25;
  int c8=h8>>26; h9+=c8; h8-=c8<<26;
  int c9=h9>>25;         h9-=c9<<25;
  s[0]=h0; s[1]=h0>>8; s[2]=h0>>16; s[3]=(h0>>24)|(h1<<2);
  s[4]=h1>>6; s[5]=h1>>14; s[6]=(h1>>22)|(h2<<3);
  s[7]=h2>>5; s[8]=h2>>13; s[9]=(h2>>21)|(h3<<5);
  s[10]=h3>>3; s[11]=h3>>11; s[12]=(h3>>19)|(h4<<6);
  s[13]=h4>>2; s[14]=h4>>10; s[15]=h4>>18;
  s[16]=h5; s[17]=h5>>8; s[18]=h5>>16; s[19]=(h5>>24)|(h6<<1);
  s[20]=h6>>7; s[21]=h6>>15; s[22]=(h6>>23)|(h7<<3);
  s[23]=h7>>5; s[24]=h7>>13; s[25]=(h7>>21)|(h8<<4);
  s[26]=h8>>4; s[27]=h8>>12; s[28]=(h8>>20)|(h9<<6);
  s[29]=h9>>2; s[30]=h9>>10; s[31]=h9>>18;
}

__device__ __forceinline__ int fe_isnegative(const fe f){
  u8 s[32];
  fe_tobytes(s,f);
  return s[0]&1;
}

// ----------------------------------------------------------------------------
// edwards25519 group arithmetic -- ref10 extended coordinates + mixed addition
// ----------------------------------------------------------------------------
typedef struct { fe X,Y,Z,T; } ge_p3;      // extended (X:Y:Z:T), x=X/Z, y=Y/Z
typedef struct { fe X,Y,Z,T; } ge_p1p1;    // "completed" intermediate
typedef struct { fe yplusx, yminusx, xy2d; } ge_precomp;   // affine precomp (Z=1)

// r = p + q, q an affine precomp point. 7 fe_mul total once paired with
// ge_p1p1_to_p3 -- cheaper than the generic extended-coord add (saves item 3).
__device__ void ge_madd(ge_p1p1* r, const ge_p3* p, const ge_precomp* q){
  fe t0;
  fe_add(r->X, p->Y, p->X);
  fe_sub(r->Y, p->Y, p->X);
  fe_mul(r->Z, r->X, q->yplusx);
  fe_mul(r->Y, r->Y, q->yminusx);
  fe_mul(r->T, q->xy2d, p->T);
  fe_add(t0, p->Z, p->Z);
  fe_sub(r->X, r->Z, r->Y);
  fe_add(r->Y, r->Z, r->Y);
  fe_add(r->Z, t0, r->T);
  fe_sub(r->T, t0, r->T);
}

__device__ void ge_p1p1_to_p3(ge_p3* r, const ge_p1p1* p){
  fe_mul(r->X, p->X, p->T);
  fe_mul(r->Y, p->Y, p->Z);
  fe_mul(r->Z, p->Z, p->T);
  fe_mul(r->T, p->X, p->Y);
}

// Fixed-base scalar mult via a precomputed window table (host-built):
//   table holds, for each of the 64 nibbles w and each digit d in 1..15, the
//   affine precomp (yplusx, yminusx, xy2d) of the point (d * 16^w) * B, laid out
//   as 30 i64 limbs (3 ref10 field elements) per (w,d) entry. Since
//   s = sum_w d_w * 16^w, s*B = sum_w table[w][d_w] -- at most 64 mixed
//   additions, no doublings, no ladder.
// This is a vanity grinder, so data-dependent table indexing (not constant-time)
// is fine and much faster than a cswap ladder.
__device__ void scalarbase(ge_p3* acc, const u8* s, const i64* table){
  fe_0(acc->X); fe_1(acc->Y); fe_1(acc->Z); fe_0(acc->T);   // identity (0:1:1:0)
  ge_precomp q;
  ge_p1p1 r;

  for(int w=0; w<64; w++){
    int d = (s[w>>1] >> ((w&1)*4)) & 0xF;
    if(d==0) continue;
    const i64* e = table + ((w*16 + d) * 30);
    #pragma unroll
    for(int i=0;i<10;i++){ q.yplusx[i]=(int)e[i]; q.yminusx[i]=(int)e[10+i]; q.xy2d[i]=(int)e[20+i]; }
    ge_madd(&r, acc, &q);
    ge_p1p1_to_p3(acc, &r);
  }
}

// Finish a projective point into the 32-byte packed pubkey, given zinv = 1/Z.
// Split out so the batched-inversion pipeline can supply a Montgomery-shared
// inverse instead of paying one fe_invert per key.
__device__ __forceinline__ void ge_pack_affine(u8* pk, const fe X, const fe Y, const fe zinv){
  fe tx, ty;
  fe_mul(ty, Y, zinv);       // affine y
  fe_mul(tx, X, zinv);       // affine x (only its parity is needed)
  fe_tobytes(pk, ty);
  pk[31] ^= fe_isnegative(tx) << 7;
}

// All-in-one fixed-base mult + pack (one inverse per key). Kept for the selftest,
// which exercises the full field/point/invert/pack path directly.
__device__ void scalarbase_pack(u8* pk, const u8* s, const i64* table){
  ge_p3 acc;
  scalarbase(&acc, s, table);
  fe zi;
  fe_invert(zi, acc.Z);
  ge_pack_affine(pk, acc.X, acc.Y, zi);
}

// ----------------------------------------------------------------------------
// base64 + tail matching
// ----------------------------------------------------------------------------
__device__ __constant__ char B64[64] =
  {'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P',
   'Q','R','S','T','U','V','W','X','Y','Z','a','b','c','d','e','f',
   'g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v',
   'w','x','y','z','0','1','2','3','4','5','6','7','8','9','+','/'};

__device__ __forceinline__ void b64_3(const u8* in, char* out){
  out[0]=B64[in[0]>>2];
  out[1]=B64[((in[0]&3)<<4)|(in[1]>>4)];
  out[2]=B64[((in[1]&15)<<2)|(in[2]>>6)];
  out[3]=B64[in[2]&63];
}

// base-26 index of an n-char lowercase tail; -1 if any char isn't a letter
// (or isn't lowercase when require_lower is set). Used for database membership.
__device__ int tail_index(const char* raw, int n, int require_lower){
  int idx=0;
  for(int i=0;i<n;i++){
    char ch=raw[i];
    if(ch>='a' && ch<='z'){ idx=idx*26+(ch-'a'); }
    else if(ch>='A' && ch<='Z'){ if(require_lower) return -1; idx=idx*26+(ch-'A'); }
    else return -1;
  }
  return idx;
}

// is_good_case: all-lower, all-upper, or Titlecase. Only called on all-letter tails.
__device__ bool good_case(const char* raw, int n){
  bool is_lower=true, is_upper=true;
  for(int i=0;i<n;i++){
    char ch=raw[i];
    if(ch>='A' && ch<='Z') is_lower=false;
    if(ch>='a' && ch<='z') is_upper=false;
  }
  if(is_lower || is_upper) return true;
  if(!(raw[0]>='A' && raw[0]<='Z')) return false;
  for(int i=1;i<n;i++) if(!(raw[i]>='a' && raw[i]<='z')) return false;
  return true;
}

// title_case: exactly Titlecase -- first char upper, the rest lower. Only called
// on all-letter tails. Stricter than good_case (no all-lower / all-upper).
__device__ bool title_case(const char* raw, int n){
  if(!(raw[0]>='A' && raw[0]<='Z')) return false;
  for(int i=1;i<n;i++) if(!(raw[i]>='a' && raw[i]<='z')) return false;
  return true;
}

// ----------------------------------------------------------------------------
// main mining pipeline -- three phases that split the per-key modular inverse
// out into one batch-wide Montgomery inversion.
//
// The per-key inverse (fe_invert: ~254 squarings + 11 mults) was roughly a third
// of the work, paid only to turn the projective point (X:Y:Z) into the affine y
// the base64 tail needs. Montgomery's trick inverts a whole chunk of Z's with a
// SINGLE fe_invert plus ~2 mults each, so phase 2 amortizes that cost ~INV_CHUNK
// to one. Phases 1 and 3 stream the points through global scratch (3 ref10 fes =
// 120 B/key); the extra traffic is trivial next to the field math it saves.
// ----------------------------------------------------------------------------

// Phase 1: hash -> clamp -> fixed-base scalar mult; stash projective (X,Y,Z).
extern "C" __global__ __launch_bounds__(256) void mine_phase1(
    const u8* __restrict__ base,        // 32-byte secret
    u64 offset, u64 ntotal,
    int* __restrict__ gX,
    int* __restrict__ gY,
    int* __restrict__ gZ,
    const i64* __restrict__ table)
{
  u64 gid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if(gid >= ntotal) return;
  u64 counter = offset + gid;

  u8 msg[40];
  #pragma unroll
  for(int i=0;i<32;i++) msg[i]=base[i];
  #pragma unroll
  for(int i=0;i<8;i++) msg[32+i]=(counter>>(8*i))&0xff;

  u8 seed[32];  sha256_40(msg, seed);
  u8 h[64];     sha512_32(seed, h);
  u8 a[32];
  #pragma unroll
  for(int i=0;i<32;i++) a[i]=h[i];
  a[0]  &= 248;
  a[31] &= 127;
  a[31] |= 64;

  ge_p3 acc;
  scalarbase(&acc, a, table);
  fe_store(gX + gid*10, acc.X);
  fe_store(gY + gid*10, acc.Y);
  fe_store(gZ + gid*10, acc.Z);
}

// Phase 2: Montgomery batch inversion. Each thread owns INV_CHUNK consecutive
// Z's and replaces them with their inverses using one fe_invert for the chunk.
//   forward:  prefix[i] = Z_0*...*Z_{i-1}          (prefix[0]=1)
//   inv       = (Z_0*...*Z_{cnt-1})^-1             (the single fe_invert)
//   backward: Z_i^-1 = prefix[i]*inv;  inv *= Z_i
#define INV_CHUNK 32
extern "C" __global__ void batch_invert(int* __restrict__ gZ, u64 ntotal){
  u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 start = t * (u64)INV_CHUNK;
  if(start >= ntotal) return;
  u64 rem = ntotal - start;
  int cnt = (int)(rem < (u64)INV_CHUNK ? rem : (u64)INV_CHUNK);

  fe prefix[INV_CHUNK];
  fe acc; fe_1(acc);
  fe z;
  for(int i=0;i<cnt;i++){
    fe_copy(prefix[i], acc);
    fe_load(z, gZ + (start+i)*10);
    fe_mul(acc, acc, z);
  }
  fe inv; fe_invert(inv, acc);
  for(int i=cnt-1;i>=0;--i){
    fe_load(z, gZ + (start+i)*10);          // original Z (not yet overwritten)
    fe zinv; fe_mul(zinv, prefix[i], inv);
    fe_store(gZ + (start+i)*10, zinv);
    fe_mul(inv, inv, z);
  }
}

// Phase 3: finish y = Y*Z^-1, pack, base64 tail, and match (same contract as
// the old monolithic kernel). gZ now holds 1/Z from phase 2.
extern "C" __global__ __launch_bounds__(256) void mine_phase3(
    const int* __restrict__ gX,
    const int* __restrict__ gY,
    const int* __restrict__ gZinv,
    u64 offset, u64 ntotal,
    int mode,                            // 0=word, 1=database
    int case_mode,                       // 0=insensitive, 1=sensitive, 2=good, 3=title
    const u8* __restrict__ target,       // word mode: lowercased (insens/good) or raw (sensitive)
    int word_len,
    const u32* __restrict__ bs4,
    const u32* __restrict__ bs5,
    const u32* __restrict__ bs6,
    const u32* __restrict__ bs7,
    int min_len,
    int max_len,
    int len_mask,                        // bit n set => length n has a real bitset
    u64* __restrict__ hit_ctr,
    int* __restrict__ hit_len,
    int* __restrict__ hit_count,
    int max_hits)
{
  u64 gid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if(gid >= ntotal) return;

  fe X, Y, zinv;
  fe_load(X, gX + gid*10);
  fe_load(Y, gY + gid*10);
  fe_load(zinv, gZinv + gid*10);

  u8 pk[32];
  ge_pack_affine(pk, X, Y, zinv);

  // last 8 base64 chars of the 68-char OpenSSH blob == base64 of pubkey bytes [26..31]
  char tail8[8];
  b64_3(pk+26, tail8);
  b64_3(pk+29, tail8+4);

  int matched_len = 0;

  if(mode == 0){
    const char* raw = tail8 + (8 - word_len);
    bool m = true;
    if(case_mode == 1){                       // sensitive: exact bytes
      for(int i=0;i<word_len;i++) if(raw[i] != (char)target[i]){ m=false; break; }
    } else {                                   // insensitive / good: lower(raw) == target
      for(int i=0;i<word_len;i++){
        char ch=raw[i];
        if(ch>='A' && ch<='Z') ch += 32;
        if(ch != (char)target[i]){ m=false; break; }
      }
    }
    if(m && case_mode==2) m = good_case(raw, word_len);
    if(m && case_mode==3) m = title_case(raw, word_len);
    if(m) matched_len = word_len;
  } else {                                      // database: longest tail first
    for(int n=max_len; n>=min_len; --n){
      if(((len_mask >> n) & 1) == 0) continue;   // no bitset for this length -> skip
      const char* raw = tail8 + (8 - n);
      int idx = tail_index(raw, n, case_mode==1 ? 1 : 0);
      if(idx < 0) continue;
      const u32* bs = (n==7)?bs7 : (n==6)?bs6 : (n==5)?bs5 : bs4;
      if(((bs[idx>>5] >> (idx&31)) & 1u) == 0) continue;
      if(case_mode==2 && !good_case(raw, n)) continue;
      if(case_mode==3 && !title_case(raw, n)) continue;
      matched_len = n;
      break;
    }
  }

  if(matched_len){
    int slot = atomicAdd(hit_count, 1);
    if(slot < max_hits){
      hit_ctr[slot] = offset + gid;
      hit_len[slot] = matched_len;
    }
  }
}
