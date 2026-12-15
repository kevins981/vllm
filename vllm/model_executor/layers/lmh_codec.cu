// Lossless re-encoding of the bf16 target lm_head (T1-030's block-exponent codec), decoded in registers straight
// into mma.sync B fragments inside the lm_head GEMM: no decoded copy of the weight exists anywhere.
// (leader-2.w22, round 12; microbench + format notes: see the record.)
//
// Block = the 32 bf16 values one lane holds as m16n8k16 B fragments of one n8 tile over a K=128 chunk:
// vocab row n8*8 + (lane>>2), cols kc*128 + 16j + 2t + {0,1} + 8*half (t = lane&3, j < 8, half < 2),
// as 16 words w[2j+half] (bf16x2). Group = the 32 blocks (lanes) of one (n8 tile, kc), 1600 B:
//   [A plane 32x16 B][B plane 32x16 B][C plane 32x16 B][32 header bytes][2 exception slots x 16 B]
// Header = max exponent (codec block), 0xFF = raw block (words 0-11 in A/B/C, 12-15 in exception slot
// = rank of the lane among the group's raw lanes), 0xFE = overflow group (>2 raw lanes: every lane raw,
// words 12-15 in side[sidx*32 + lane], sidx in exception slot 0 word 0).
// Group order: g = n8 * KC + kc.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// ---- T1-030 codec (host_staged_ar.cu enc_block / dec_quad / dec_block, verbatim math) ----
static __device__ __forceinline__ void enc_block(uint4 r0, uint4 r1, uint4 r2, uint4 r3,
                                                 uint4& a, uint4& b, uint4& c, uint8_t& h) {
  const uint32_t w[16] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w,
                          r2.x, r2.y, r2.z, r2.w, r3.x, r3.y, r3.z, r3.w};
  uint32_t sm[8], e[8], code[8];
  uint32_t m = 0;
#pragma unroll
  for (int q = 0; q < 8; q++) {
    uint32_t P0 = __byte_perm(w[2 * q], w[2 * q + 1], 0x6420);
    uint32_t P1 = __byte_perm(w[2 * q], w[2 * q + 1], 0x7531);
    sm[q] = (P1 & 0x80808080u) | (P0 & 0x7F7F7F7Fu);
    e[q] = ((P1 << 1) & 0xFEFEFEFEu) | ((P0 >> 7) & 0x01010101u);
    m = __vmaxu4(m, e[q]);
  }
  m = __vmaxu4(m, m >> 16); m = __vmaxu4(m, m >> 8);
  const uint32_t mx = m & 0xFF, mb = mx * 0x01010101u;
  uint32_t bad = (mx == 255u);
#pragma unroll
  for (int q = 0; q < 8; q++) {
    uint32_t off = mb - e[q];
    uint32_t z = __vcmpeq4(e[q], 0u);
    bad |= __vcmpgtu4(off, 0x0E0E0E0Eu) & ~z;
    code[q] = (off & ~z) | (0x0F0F0F0Fu & z);
  }
  a = make_uint4(sm[0], sm[1], sm[2], sm[3]); b = make_uint4(sm[4], sm[5], sm[6], sm[7]);
  c = make_uint4(code[0] | (code[1] << 4), code[2] | (code[3] << 4), code[4] | (code[5] << 4), code[6] | (code[7] << 4));
  h = (uint8_t)mx;
  if (bad) { a = r0; b = r1; c = r2; h = 0xFF; }
}
static __device__ __forceinline__ void dec_quad(uint32_t smw, uint32_t code, uint32_t mb, uint32_t& w0, uint32_t& w1) {
  uint32_t z = __vcmpeq4(code, 0x0F0F0F0Fu);
  uint32_t e = (mb - (code & ~z)) & ~z;
  uint32_t P0 = (smw & 0x7F7F7F7Fu) | ((e << 7) & 0x80808080u);
  uint32_t P1 = (smw & 0x80808080u) | ((e >> 1) & 0x7F7F7F7Fu);
  w0 = __byte_perm(P0, P1, 0x5140); w1 = __byte_perm(P0, P1, 0x7362);
}

#define GROUP_BYTES 1600
#define CEX 2

// gather the 16 words of block (n8, kc, lane) from row-major W [N][K]
static __device__ __forceinline__ void gather_block(const uint32_t* W, long K, int n8, int kc, int lane, uint32_t w[16]) {
  const int row = n8 * 8 + (lane >> 2), t = lane & 3;
  const uint32_t* p = W + ((long)row * K + (long)kc * 128) / 2;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    w[2 * j + 0] = p[(16 * j + 2 * t) / 2];
    w[2 * j + 1] = p[(16 * j + 2 * t + 8) / 2];
  }
}

// one warp per group. side: overflow table (uint4 per lane), side_cnt: allocation counter
__global__ void encode_kernel(const uint32_t* __restrict__ W, long N, long K, uint8_t* __restrict__ out,
                              uint4* __restrict__ side, int* side_cnt, int side_cap, int* stats) {
  const int lane = threadIdx.x & 31;
  const long KC = K / 128, ngroups = (N / 8) * KC;
  const long g = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (g >= ngroups) return;
  const int n8 = g / KC, kc = g % KC;
  uint32_t w[16];
  gather_block(W, K, n8, kc, lane, w);
  uint4 r0 = make_uint4(w[0], w[1], w[2], w[3]), r1 = make_uint4(w[4], w[5], w[6], w[7]);
  uint4 r2 = make_uint4(w[8], w[9], w[10], w[11]), r3 = make_uint4(w[12], w[13], w[14], w[15]);
  uint4 a, b, c; uint8_t h;
  enc_block(r0, r1, r2, r3, a, b, c, h);
  uint8_t* G = out + g * GROUP_BYTES;
  const unsigned raw = __ballot_sync(0xffffffffu, h == 0xFF);
  const int nraw = __popc(raw);
  if (nraw > CEX) {
    int sidx = 0;
    if (lane == 0) { sidx = atomicAdd(side_cnt, 1); atomicAdd(stats + 1, 1); }
    sidx = __shfl_sync(0xffffffffu, sidx, 0);
    if (sidx >= side_cap) { if (lane == 0) atomicAdd(stats + 2, 1); return; }  // caller checks stats[2] == 0
    a = r0; b = r1; c = r2; h = 0xFE;
    side[(long)sidx * 32 + lane] = r3;
    if (lane == 0) *reinterpret_cast<uint4*>(G + 1536 + 32) = make_uint4((uint32_t)sidx, 0, 0, 0);
  } else if (h == 0xFF) {
    const int rank = __popc(raw & ((1u << lane) - 1));
    *reinterpret_cast<uint4*>(G + 1536 + 32 + 16 * rank) = r3;
  }
  if (lane == 0) atomicAdd(stats, nraw);
  reinterpret_cast<uint4*>(G)[lane] = a;
  reinterpret_cast<uint4*>(G + 512)[lane] = b;
  reinterpret_cast<uint4*>(G + 1024)[lane] = c;
  G[1536 + lane] = h;
}

struct WFrag { uint4 a, b, c, hx; };  // hx = this lane's 16 B of the header region (lane & 3)

static __device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
static __device__ __forceinline__ void load_group(const uint8_t* G, int lane, WFrag& f) {
  f.a = ldg_nc(G + 16 * lane);
  f.b = ldg_nc(G + 512 + 16 * lane);
  f.c = ldg_nc(G + 1024 + 16 * lane);
  f.hx = ldg_nc(G + 1536 + 16 * (lane & 3));
}
static __device__ __forceinline__ uint32_t sel4(uint4 v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// decode this lane's block into 16 words (B fragments for j = 0..7: b0 = w[2j], b1 = w[2j+1])
static __device__ __forceinline__ void decode_group(const WFrag& f, int lane, const uint4* __restrict__ side, uint32_t w[16]) {
  // header byte of lane L lives in region bytes [0, 32): uint4 #(L>>4) (held by lanes with (lane&3) == L>>4)
  uint4 hv;
  hv.x = __shfl_sync(0xffffffffu, f.hx.x, lane >> 4); hv.y = __shfl_sync(0xffffffffu, f.hx.y, lane >> 4);
  hv.z = __shfl_sync(0xffffffffu, f.hx.z, lane >> 4); hv.w = __shfl_sync(0xffffffffu, f.hx.w, lane >> 4);
  const uint32_t hw = sel4(hv, (lane >> 2) & 3);
  const uint32_t h = (hw >> (8 * (lane & 3))) & 0xFF;
  const bool is_raw = h >= 0xFE;
  const unsigned raw = __ballot_sync(0xffffffffu, is_raw);
  if (raw == 0) {  // fast path: whole group coded
    const uint32_t mb = h * 0x01010101u;
    const uint32_t cw[4] = {f.c.x, f.c.y, f.c.z, f.c.w};
    const uint32_t sw[8] = {f.a.x, f.a.y, f.a.z, f.a.w, f.b.x, f.b.y, f.b.z, f.b.w};
#pragma unroll
    for (int q = 0; q < 8; q++) {
      uint32_t code = (cw[q >> 1] >> (4 * (q & 1))) & 0x0F0F0F0Fu;
      dec_quad(sw[q], code, mb, w[2 * q], w[2 * q + 1]);
    }
    return;
  }
  // slow path (0.27% of blocks touch ~8% of groups): exception slots are bytes [32, 64) = uint4 #2, #3
  const int rank = __popc(raw & ((1u << lane) - 1));
  uint4 ex;
  ex.x = __shfl_sync(0xffffffffu, f.hx.x, 2 + (rank & 1));
  ex.y = __shfl_sync(0xffffffffu, f.hx.y, 2 + (rank & 1));
  ex.z = __shfl_sync(0xffffffffu, f.hx.z, 2 + (rank & 1));
  ex.w = __shfl_sync(0xffffffffu, f.hx.w, 2 + (rank & 1));
  const uint32_t sidx = __shfl_sync(0xffffffffu, f.hx.x, 2);
  if (h == 0xFE) ex = side[(long)sidx * 32 + lane];
  if (is_raw) {
    w[0] = f.a.x; w[1] = f.a.y; w[2] = f.a.z; w[3] = f.a.w;
    w[4] = f.b.x; w[5] = f.b.y; w[6] = f.b.z; w[7] = f.b.w;
    w[8] = f.c.x; w[9] = f.c.y; w[10] = f.c.z; w[11] = f.c.w;
    w[12] = ex.x; w[13] = ex.y; w[14] = ex.z; w[15] = ex.w;
  } else {
    const uint32_t mb = h * 0x01010101u;
    const uint32_t cw[4] = {f.c.x, f.c.y, f.c.z, f.c.w};
    const uint32_t sw[8] = {f.a.x, f.a.y, f.a.z, f.a.w, f.b.x, f.b.y, f.b.z, f.b.w};
#pragma unroll
    for (int q = 0; q < 8; q++) {
      uint32_t code = (cw[q >> 1] >> (4 * (q & 1))) & 0x0F0F0F0Fu;
      dec_quad(sw[q], code, mb, w[2 * q], w[2 * q + 1]);
    }
  }
}

// verification: decode every group and compare to the original W (count mismatching words)
__global__ void verify_kernel(const uint32_t* __restrict__ W, long N, long K, const uint8_t* __restrict__ enc,
                              const uint4* __restrict__ side, unsigned long long* bad) {
  const int lane = threadIdx.x & 31;
  const long KC = K / 128, ngroups = (N / 8) * KC;
  const long g = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (g >= ngroups) return;
  WFrag f; load_group(enc + g * GROUP_BYTES, lane, f);
  uint32_t w[16], r[16];
  decode_group(f, lane, side, w);
  gather_block(W, K, g / KC, g % KC, lane, r);
  int nb = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) nb += (w[i] != r[i]);
  if (nb) atomicAdd(bad, (unsigned long long)nb);
}

static __device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gmem), "r"(sz));
}
static __device__ __forceinline__ void ldsm_x4(const void* smem, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
static __device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// logits[M][N] = X[M][K] . W[N][K]^T, W given encoded. MT m16 tiles (M <= 16 MT), NT n8 tiles per warp.
template <int MT, int NT, int WARPS, int STAGES, bool OUT_FP32>
__global__ void __launch_bounds__(WARPS * 32)
lmh_gemm_kernel(const __nv_bfloat16* __restrict__ X, int M, long K, const uint8_t* __restrict__ enc,
                const uint4* __restrict__ side, long N, void* __restrict__ out_void) {
  extern __shared__ uint4 smem[];  // [STAGES][MT*16 rows][16 vec] swizzled
  constexpr int ROWS = MT * 16, VEC_PER_STAGE = ROWS * 16;
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, tid = threadIdx.x;
  const long KC = K / 128;
  const long n8_base = ((long)blockIdx.x * WARPS + warp) * NT;
  const bool warp_active = n8_base * 8 < N;

  auto load_x = [&](int kc, int stage) {
    uint4* s = smem + stage * VEC_PER_STAGE;
    for (int v = tid; v < VEC_PER_STAGE; v += WARPS * 32) {
      const int r = v >> 4, c = v & 15;
      const bool ok = r < M;
      const __nv_bfloat16* src = X + (long)(ok ? r : 0) * K + (long)kc * 128 + c * 8;
      cp_async16(s + r * 16 + (c ^ (r & 7)), src, ok);
    }
  };
#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    if (s < KC) load_x(s, s);
    asm volatile("cp.async.commit_group;");
  }
  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

  WFrag cur[NT], nxt[NT];
  if (warp_active) {
#pragma unroll
    for (int nt = 0; nt < NT; nt++) load_group(enc + ((n8_base + nt) * KC + 0) * GROUP_BYTES, lane, cur[nt]);
  }
  for (long kc = 0; kc < KC; kc++) {
    if (warp_active && kc + 1 < KC) {  // register prefetch of the next K chunk's encoded groups
#pragma unroll
      for (int nt = 0; nt < NT; nt++) load_group(enc + ((n8_base + nt) * KC + kc + 1) * GROUP_BYTES, lane, nxt[nt]);
    }
    asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
    __syncthreads();
    {
      const long kn = kc + STAGES - 1;
      if (kn < KC) load_x(kn, kn % STAGES);
      asm volatile("cp.async.commit_group;");
    }
    if (warp_active) {
      uint32_t bw[NT][16];
#pragma unroll
      for (int nt = 0; nt < NT; nt++) decode_group(cur[nt], lane, side, bw[nt]);
      const uint4* s = smem + (kc % STAGES) * VEC_PER_STAGE;
#pragma unroll
      for (int j = 0; j < 8; j++) {  // k16 steps in ascending k: fp32 accumulation over all of K in order
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          uint32_t a[4];
          const int q = lane >> 3, r = mt * 16 + (q & 1) * 8 + (lane & 7), c = 2 * j + (q >> 1);
          ldsm_x4(s + r * 16 + (c ^ (r & 7)), a[0], a[1], a[2], a[3]);
#pragma unroll
          for (int nt = 0; nt < NT; nt++) mma16816(acc[mt][nt], a, bw[nt][2 * j], bw[nt][2 * j + 1]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT; nt++) cur[nt] = nxt[nt];
    }
  }
  asm volatile("cp.async.wait_group 0;");
  if (!warp_active) return;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const long col = (n8_base + nt) * 8 + 2 * t;
      if (col >= N) continue;
      const int r0 = mt * 16 + g, r1 = r0 + 8;
      if constexpr (OUT_FP32) {
        float* out = reinterpret_cast<float*>(out_void);
        if (r0 < M) *reinterpret_cast<float2*>(out + (long)r0 * N + col) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
        if (r1 < M) *reinterpret_cast<float2*>(out + (long)r1 * N + col) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
      } else {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(out_void);
        if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (long)r0 * N + col) = __float22bfloat162_rn(make_float2(acc[mt][nt][0], acc[mt][nt][1]));
        if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (long)r1 * N + col) = __float22bfloat162_rn(make_float2(acc[mt][nt][2], acc[mt][nt][3]));
      }
    }
}

// ---- host ----
std::vector<int64_t> encode(torch::Tensor W, torch::Tensor enc, torch::Tensor side) {
  TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.is_contiguous() && W.dim() == 2);
  const long N = W.size(0), K = W.size(1);
  TORCH_CHECK(N % 8 == 0 && K % 128 == 0);
  const long ng = (N / 8) * (K / 128);
  TORCH_CHECK(enc.is_cuda() && enc.numel() >= ng * GROUP_BYTES);
  auto stats = torch::zeros({4}, W.options().dtype(torch::kInt32));
  const int side_cap = side.numel() * side.element_size() / (32 * 16);
  encode_kernel<<<(ng + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint32_t*)W.data_ptr(), N, K, (uint8_t*)enc.data_ptr(), (uint4*)side.data_ptr(),
      stats.data_ptr<int>() + 3, side_cap, stats.data_ptr<int>());
  auto s = stats.cpu();
  // raw blocks, overflow groups, side-table capacity misses, side groups used
  return {s[0].item<int>(), s[1].item<int>(), s[2].item<int>(), s[3].item<int>()};
}
int64_t verify(torch::Tensor W, torch::Tensor enc, torch::Tensor side) {
  const long N = W.size(0), K = W.size(1), ng = (N / 8) * (K / 128);
  auto bad = torch::zeros({1}, W.options().dtype(torch::kInt64));
  verify_kernel<<<(ng + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint32_t*)W.data_ptr(), N, K, (const uint8_t*)enc.data_ptr(), (const uint4*)side.data_ptr(),
      (unsigned long long*)bad.data_ptr());
  return bad.cpu().item<int64_t>();
}
template <int MT, int NT, int WARPS, int STAGES, bool OUT_FP32>
static void launch(const torch::Tensor& X, const torch::Tensor& enc, const torch::Tensor& side, int64_t N, torch::Tensor& out) {
  const int M = X.size(0); const long K = X.size(1);
  const long n8 = N / 8, per_cta = (long)WARPS * NT;
  const int grid = (n8 + per_cta - 1) / per_cta;
  const int smem = STAGES * MT * 16 * 16 * 16;
  auto k = lmh_gemm_kernel<MT, NT, WARPS, STAGES, OUT_FP32>;
  static bool init = false;  // set before graph capture (the load-time self-check calls every MT)
  if (!init) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
  k<<<grid, WARPS * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)X.data_ptr(), M, K, (const uint8_t*)enc.data_ptr(), (const uint4*)side.data_ptr(), N,
      out.data_ptr());
}
// out[M][N] = X[M][K] . W^T (bf16 in, bf16 or fp32 out, fp32 accumulation over all of K in order). 1 <= M <= 64.
// Tiles (microbench, order 0): MT <= 3: NT1 x 8 warps x 4 stages; MT = 4: NT2 x 4 warps x 3 stages.
void gemm(torch::Tensor X, torch::Tensor enc, torch::Tensor side, int64_t N, torch::Tensor out) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.is_contiguous() && X.size(1) % 128 == 0);
  const bool fp32 = (out.dtype() == torch::kFloat32);
  TORCH_CHECK(out.is_contiguous() && (fp32 || out.dtype() == torch::kBFloat16) && out.size(0) == X.size(0) && out.size(1) == N);
  const int M = X.size(0); TORCH_CHECK(M >= 1 && M <= 64);
  if (fp32) {
    switch ((M + 15) / 16) {
      case 1: launch<1, 1, 8, 4, true>(X, enc, side, N, out); break;
      case 2: launch<2, 1, 8, 4, true>(X, enc, side, N, out); break;
      case 3: launch<3, 1, 8, 4, true>(X, enc, side, N, out); break;
      default: launch<4, 2, 4, 3, true>(X, enc, side, N, out); break;
    }
  } else {
    switch ((M + 15) / 16) {
      case 1: launch<1, 1, 8, 4, false>(X, enc, side, N, out); break;
      case 2: launch<2, 1, 8, 4, false>(X, enc, side, N, out); break;
      case 3: launch<3, 1, 8, 4, false>(X, enc, side, N, out); break;
      default: launch<4, 2, 4, 3, false>(X, enc, side, N, out); break;
    }
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode", &encode); m.def("verify", &verify); m.def("gemm", &gemm);
}
