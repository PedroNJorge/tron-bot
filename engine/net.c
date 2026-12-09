#include "net.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x4E4F5254u // "TRON"
#define VERSION 1u
#define SIZE 128
#define FEATURES 16

/* Where the compiler can, build every kernel twice (AVX2 and a plain version)
 * and pick at run time, so the same library is safe on any x86-64 machine. */
#if defined(__GNUC__) && defined(__x86_64__) && defined(__linux__) && !defined(__clang__)
#define MULTI __attribute__((target_clones("avx2,fma", "default")))
#else
#define MULTI
#endif
#define INLINE static inline __attribute__((always_inline))

/*
 * Layout: channels last. A 3x3 convolution keeps weights as [ky][kx][in][out]
 * so the loop over output channels is contiguous. `circular` wraps around the
 * edges (a torus); otherwise outside cells count as zero.
 */
// Eight floats at a time. Unaligned loads are allowed, so any weight offset works.
typedef float v8 __attribute__((vector_size(32), aligned(4)));

INLINE void relu_store(const v8 *acc, int vectors, float *dest) {
  for (int j = 0; j < vectors; j++) {
    float lane[8];
    __builtin_memcpy(lane, &acc[j], sizeof lane);
    for (int k = 0; k < 8; k++)
      dest[8 * j + k] = lane[k] > 0.0f ? lane[k] : 0.0f; // ReLU
  }
}

INLINE void conv3(const float *in, int height, int width, int cin, const float *w, const float *b,
                  int cout, int stride, int circular, int skip_zero, float *out) {
  int out_h = (height + stride - 1) / stride, out_w = (width + stride - 1) / stride;
  int vectors = cout / 8; // cout is 8, 16 or 32
  for (int oy = 0; oy < out_h; oy++)
    for (int ox = 0; ox < out_w; ox++) {
      v8 acc[4];
      for (int j = 0; j < vectors; j++)
        acc[j] = *(const v8 *)(b + 8 * j);
      for (int ky = 0; ky < 3; ky++) {
        int iy = oy * stride + ky - 1;
        if (circular)
          iy = iy < 0 ? iy + height : iy >= height ? iy - height : iy;
        else if (iy < 0 || iy >= height)
          continue;
        for (int kx = 0; kx < 3; kx++) {
          int ix = ox * stride + kx - 1;
          if (circular)
            ix = ix < 0 ? ix + width : ix >= width ? ix - width : ix;
          else if (ix < 0 || ix >= width)
            continue;
          const float *pixel = in + ((size_t)iy * width + ix) * cin;
          const float *kernel = w + (size_t)(ky * 3 + kx) * cin * cout;
          for (int ci = 0; ci < cin; ci++) {
            float v = pixel[ci];
            if (skip_zero && v == 0.0f)
              continue;
            const float *row = kernel + ci * cout;
            for (int j = 0; j < vectors; j++)
              acc[j] += *(const v8 *)(row + 8 * j) * v;
          }
        }
      }
      relu_store(acc, vectors, out + ((size_t)oy * out_w + ox) * cout);
    }
}

INLINE void conv1(const float *in, int pixels, int cin, const float *w, const float *b, int cout, float *out) {
  int vectors = cout / 8;
  for (int p = 0; p < pixels; p++) {
    v8 acc[4];
    for (int j = 0; j < vectors; j++)
      acc[j] = *(const v8 *)(b + 8 * j);
    for (int ci = 0; ci < cin; ci++) {
      float v = in[p * cin + ci];
      for (int j = 0; j < vectors; j++)
        acc[j] += *(const v8 *)(w + ci * cout + 8 * j) * v;
    }
    relu_store(acc, vectors, out + p * cout);
  }
}

#define CONV3(name, H, W, CIN, COUT, STRIDE, CIRC, SKIP)                                         \
  MULTI static void name(const float *in, const float *w, const float *b, float *out) {          \
    conv3(in, H, W, CIN, w, b, COUT, STRIDE, CIRC, SKIP, out);                                   \
  }

CONV3(full1, 128, 128, 2, 8, 2, 1, 1)
CONV3(full2, 64, 64, 8, 16, 2, 1, 0)
CONV3(full3, 32, 32, 16, 32, 2, 1, 0)
CONV3(full4, 16, 16, 32, 32, 2, 1, 0)
CONV3(full5, 8, 8, 32, 32, 1, 1, 0)
CONV3(full6, 8, 8, 32, 32, 1, 1, 0)
CONV3(near1, 15, 15, 2, 16, 1, 0, 1)
CONV3(near2, 15, 15, 16, 16, 1, 0, 0)
CONV3(near3, 15, 15, 16, 32, 2, 0, 0)

MULTI static void full_head(const float *in, const float *w, const float *b, float *out) {
  conv1(in, 64, 32, w, b, 8, out);
}
MULTI static void near_head(const float *in, const float *w, const float *b, float *out) {
  conv1(in, 64, 32, w, b, 8, out);
}

// h[64] = ReLU(bias + sum_i x[i] * w[i][:])
MULTI static void trunk(const float *x, const float *w, const float *b, float *h) {
  v8 acc[8];
  for (int j = 0; j < 8; j++)
    acc[j] = *(const v8 *)(b + 8 * j);
  for (int i = 0; i < 1024 + FEATURES; i++) {
    float v = x[i];
    if (v == 0.0f)
      continue; // most ReLU outputs are zero
    for (int j = 0; j < 8; j++)
      acc[j] += *(const v8 *)(w + i * 64 + 8 * j) * v;
  }
  relu_store(acc, 8, h);
}

typedef struct {
  const float *w, *b;
} Layer;

struct Net {
  float *data;
  Layer full[6], full_head, near[3], near_head, trunk, policy, value;
  float board[SIZE * SIZE * 2];
  float near_board[15 * 15 * 2];
  float ping[64 * 64 * 8], pong[32 * 32 * 16];
  float x[1024 + FEATURES], h[64];
};

static const struct {
  int weights, biases;
} SIZES[] = {
    {9 * 2 * 8, 8},      {9 * 8 * 16, 16},   {9 * 16 * 32, 32}, {9 * 32 * 32, 32}, {9 * 32 * 32, 32},
    {9 * 32 * 32, 32},   {32 * 8, 8},        {9 * 2 * 16, 16},  {9 * 16 * 16, 16}, {9 * 16 * 32, 32},
    {32 * 8, 8},         {(1024 + FEATURES) * 64, 64}, {64 * 3, 3}, {64, 1}};

Net *net_load(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  uint32_t header[4];
  size_t expected = 0;
  for (size_t i = 0; i < sizeof SIZES / sizeof *SIZES; i++)
    expected += (size_t)(SIZES[i].weights + SIZES[i].biases);
  if (fread(header, sizeof header, 1, f) != 1 || header[0] != MAGIC || header[1] != VERSION ||
      header[2] != expected || header[3] != FEATURES) {
    fclose(f);
    return NULL;
  }
  Net *net = calloc(1, sizeof *net);
  net->data = malloc(expected * sizeof *net->data);
  if (!net->data || fread(net->data, sizeof *net->data, expected, f) != expected) {
    fclose(f);
    net_free(net);
    return NULL;
  }
  fclose(f);

  Layer layers[14];
  const float *cursor = net->data;
  for (int i = 0; i < 14; i++) {
    layers[i].w = cursor;
    layers[i].b = cursor + SIZES[i].weights;
    cursor += SIZES[i].weights + SIZES[i].biases;
  }
  for (int i = 0; i < 6; i++)
    net->full[i] = layers[i];
  net->full_head = layers[6];
  for (int i = 0; i < 3; i++)
    net->near[i] = layers[7 + i];
  net->near_head = layers[10];
  net->trunk = layers[11];
  net->policy = layers[12];
  net->value = layers[13];
  return net;
}

void net_free(Net *net) {
  if (!net)
    return;
  free(net->data);
  free(net);
}

void net_forward(Net *net, const uint8_t occupied[2048], const int16_t heads[19], const float features[16],
                 float logits[3], float *value) {
  // Channel 0: occupied cells, channel 1: opponent heads. Row-major, channels last.
  memset(net->board, 0, sizeof net->board);
  for (int i = 0; i < SIZE * SIZE / 8; i++) {
    unsigned bits = occupied[i];
    while (bits) {
      int bit = 7 - __builtin_ctz(bits);
      net->board[(i * 8 + bit) * 2] = 1.0f;
      bits &= bits - 1;
    }
  }
  for (int i = 0; i < 19; i++)
    if (heads[i] >= 0)
      net->board[heads[i] * 2 + 1] = 1.0f;

  // Whole board: four stride-2 steps, two more at 8 x 8, then 1 x 1.
  full1(net->board, net->full[0].w, net->full[0].b, net->ping);
  full2(net->ping, net->full[1].w, net->full[1].b, net->pong);
  full3(net->pong, net->full[2].w, net->full[2].b, net->ping);
  full4(net->ping, net->full[3].w, net->full[3].b, net->pong);
  full5(net->pong, net->full[4].w, net->full[4].b, net->ping);
  full6(net->ping, net->full[5].w, net->full[5].b, net->pong);
  full_head(net->pong, net->full_head.w, net->full_head.b, net->x);

  // Around our head: rows and columns 57..71 at full resolution.
  for (int y = 0; y < 15; y++)
    memcpy(net->near_board + y * 15 * 2, net->board + ((57 + y) * SIZE + 57) * 2, 15 * 2 * sizeof(float));
  near1(net->near_board, net->near[0].w, net->near[0].b, net->ping);
  near2(net->ping, net->near[1].w, net->near[1].b, net->pong);
  near3(net->pong, net->near[2].w, net->near[2].b, net->ping);
  near_head(net->ping, net->near_head.w, net->near_head.b, net->x + 512);

  memcpy(net->x + 1024, features, FEATURES * sizeof(float));
  trunk(net->x, net->trunk.w, net->trunk.b, net->h);

  for (int o = 0; o < 3; o++) {
    float s = net->policy.b[o];
    for (int i = 0; i < 64; i++)
      s += net->h[i] * net->policy.w[i * 3 + o];
    logits[o] = s;
  }
  float v = net->value.b[0];
  for (int i = 0; i < 64; i++)
    v += net->h[i] * net->value.w[i];
  *value = tanhf(v);
}
