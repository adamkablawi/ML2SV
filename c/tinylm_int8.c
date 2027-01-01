/* Integer-only inference for TinyLM, with the same interface as tinylm.c.
 *
 * Weights and all matrix-multiply inputs are 8-bit, and sums are int32. Each
 * weight row has its own scale, so each output has its own rescale. The residual
 * stream and RMSNorm gains are int16. Floating point is used only at the end of
 * tinylm_forward, to report logits in real units.
 *
 * Right-shifting a negative number must be an arithmetic shift, as it is on all
 * common compilers. Buffers are static, so tinylm_forward is not reentrant. */
#include "tinylm.h"
#include "weights_int8.h"

#define HEAD_DIM (D / N_HEADS)

static int32_t clamp(int64_t v, int32_t limit) {
    return v > limit ? limit : v < -limit ? -limit : (int32_t)v;
}

static int64_t round_shift(int64_t v, int s) {
    return (v + ((int64_t)1 << (s - 1))) >> s;
}

static int64_t rescale(int64_t v, Rescale r) { return round_shift(v * r.m, r.s); }

static int32_t dot(const int8_t *a, const int8_t *b, int n) {
    int32_t sum = 0;
    for (int i = 0; i < n; i++) sum += (int32_t)a[i] * b[i];
    return sum;
}

/* y = W x, rescaled to int8 */
static void matvec(const int8_t *W, const int8_t *x, int8_t *y, int rows, int cols, const Rescale *r) {
    for (int i = 0; i < rows; i++)
        y[i] = (int8_t)clamp(rescale(dot(W + i * cols, x, cols), r[i]), 127);
}

/* add a rescaled sum to one element of the residual stream */
static int16_t add_residual(int16_t x, int32_t sum, Rescale r) {
    return (int16_t)clamp(x + rescale(sum, r), 32767);
}

/* floor(sqrt(v)), one result bit per step */
static uint32_t isqrt(uint64_t v) {
    uint64_t root = 0, bit = (uint64_t)1 << 62;
    while (bit > v) bit >>= 2;
    for (; bit; bit >>= 2) {
        if (v >= root + bit) { v -= root + bit; root = (root >> 1) + bit; }
        else root >>= 1;
    }
    return (uint32_t)root;
}

/* One square root and one division per vector. The root has 4 fraction bits. */
static void rmsnorm(const int16_t *x, const int16_t *gain, int shift, int8_t *y) {
    uint64_t sum = NORM_EPS;
    for (int i = 0; i < D; i++) sum += (uint64_t)((int64_t)x[i] * x[i]);
    int64_t inv = ((int64_t)1 << 46) / isqrt(sum << 8);
    for (int i = 0; i < D; i++)
        y[i] = (int8_t)clamp(round_shift(x[i] * inv * gain[i], 42 + shift), 127);
}

/* x += attention(norm1(x)) */
static void attention(int l, int16_t x[][D], int n) {
    static int8_t q[CTX][D], k[CTX][D], v[CTX][D];
    int8_t h[D], y[D];
    int32_t score[CTX];

    for (int t = 0; t < n; t++) {
        rmsnorm(x[t], NORM1[l], NORM1_SHIFT[l], h);
        matvec(&WQ[l][0][0], h, q[t], D, D, RQ_WQ[l]);
        matvec(&WK[l][0][0], h, k[t], D, D, RQ_WK[l]);
        matvec(&WV[l][0][0], h, v[t], D, D, RQ_WV[l]);
    }
    for (int t = 0; t < n; t++) {
        for (int o = 0; o < D; o += HEAD_DIM) {     /* o = first index of this head */
            int32_t max = INT32_MIN, total = 0, acc[HEAD_DIM] = {0};
            for (int s = 0; s <= t; s++) {          /* causal: only look back */
                score[s] = dot(&q[t][o], &k[s][o], HEAD_DIM);
                if (score[s] > max) max = score[s];
            }
            /* softmax: look up exp(score - max), then divide by the total */
            for (int s = 0; s <= t; s++) {
                int64_t idx = rescale(max - score[s], RQ_SCORE[l]);
                int32_t w = idx < EXP_SIZE ? EXP_TABLE[idx] : 0;
                total += w;
                for (int i = 0; i < HEAD_DIM; i++) acc[i] += w * v[s][o + i];
            }
            int64_t inv = ((int64_t)1 << 31) / total;
            for (int i = 0; i < HEAD_DIM; i++)      /* the average is Q15 before rescaling */
                y[o + i] = (int8_t)clamp(rescale(round_shift(acc[i] * inv, 16), RQ_AVG[l]), 127);
        }
        for (int i = 0; i < D; i++) x[t][i] = add_residual(x[t][i], dot(WO[l][i], y, D), RQ_WO[l][i]);
    }
}

/* x += ffn(norm2(x)) */
static void ffn(int l, int16_t x[D]) {
    int8_t h[D];
    uint8_t up[D_FF];
    rmsnorm(x, NORM2[l], NORM2_SHIFT[l], h);
    for (int i = 0; i < D_FF; i++) {
        int64_t v = rescale(dot(UP[l][i], h, D), RQ_UP[l][i]);
        up[i] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;     /* ReLU */
    }
    for (int i = 0; i < D; i++) {
        int32_t sum = 0;
        for (int j = 0; j < D_FF; j++) sum += (int32_t)DOWN[l][i][j] * up[j];
        x[i] = add_residual(x[i], sum, RQ_DOWN[l][i]);
    }
}

int tinylm_forward(const int *ids, int n, float *logits) {
    static int16_t x[CTX][D];
    int8_t h[D];

    if (n < 1 || n > CTX) return -1;
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || ids[t] >= VOCAB) return -1;
        for (int i = 0; i < D; i++)
            x[t][i] = (int16_t)clamp(rescale(TOK[ids[t]][i], RQ_TOK[ids[t]]) +
                                     rescale(POS[t][i], RQ_POS[t]), 32767);
    }
    for (int l = 0; l < N_LAYERS; l++) {
        attention(l, x, n);
        for (int t = 0; t < n; t++) ffn(l, x[t]);
    }
    rmsnorm(x[n - 1], NORM_F, NORM_F_SHIFT, h);
    for (int i = 0; i < VOCAB; i++)                 /* output head is tied to TOK */
        logits[i] = (float)rescale(dot(TOK[i], h, D), RQ_LOGIT[i]) / (1 << LOGIT_BITS);
    return 0;
}

int tinylm_vocab(void) { return VOCAB; }
int tinylm_ctx(void) { return CTX; }

int tinylm_encode(char c) {
    for (int i = 0; i < VOCAB; i++) if (CHARS[i] == (unsigned char)c) return i;
    return -1;
}

char tinylm_decode(int id) { return (char)CHARS[id]; }
