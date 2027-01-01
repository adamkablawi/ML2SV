/* Float32 inference for TinyLM (scripts/model.py). Buffers are static: no
 * malloc, but tinylm_forward is not reentrant. */
#include "tinylm.h"
#include "weights.h"
#include <math.h>
#include <string.h>

#define HEAD_DIM (D / N_HEADS)

/* y = W x, with W stored row-major as (rows, cols) */
static void matvec(const float *W, const float *x, float *y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) sum += W[r * cols + c] * x[c];
        y[r] = sum;
    }
}

static void rmsnorm(const float *x, const float *g, float *y) {
    float ms = 0.0f;
    for (int i = 0; i < D; i++) ms += x[i] * x[i];
    float scale = 1.0f / sqrtf(ms / D + 1e-5f);
    for (int i = 0; i < D; i++) y[i] = x[i] * scale * g[i];
}

static void softmax(float *x, int n) {
    float max = x[0], sum = 0.0f;
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

/* x += attention(norm1(x)) */
static void attention(int layer, float x[][D], int n) {
    static float q[CTX][D], k[CTX][D], v[CTX][D];
    float h[D], y[D], w[CTX];
    const float inv_sqrt = 1.0f / sqrtf((float)HEAD_DIM);

    for (int t = 0; t < n; t++) {
        rmsnorm(x[t], NORM1[layer], h);
        matvec(&WQ[layer][0][0], h, q[t], D, D);
        matvec(&WK[layer][0][0], h, k[t], D, D);
        matvec(&WV[layer][0][0], h, v[t], D, D);
    }
    for (int t = 0; t < n; t++) {
        memset(y, 0, sizeof y);
        for (int o = 0; o < D; o += HEAD_DIM) {     /* o = first index of this head */
            for (int s = 0; s <= t; s++) {          /* causal: only look back */
                float dot = 0.0f;
                for (int i = 0; i < HEAD_DIM; i++) dot += q[t][o + i] * k[s][o + i];
                w[s] = dot * inv_sqrt;
            }
            softmax(w, t + 1);
            for (int s = 0; s <= t; s++)
                for (int i = 0; i < HEAD_DIM; i++) y[o + i] += w[s] * v[s][o + i];
        }
        matvec(&WO[layer][0][0], y, h, D, D);
        for (int i = 0; i < D; i++) x[t][i] += h[i];
    }
}

/* x += ffn(norm2(x)) */
static void ffn(int layer, float x[D]) {
    float h[D], up[D_FF];
    rmsnorm(x, NORM2[layer], h);
    matvec(&UP[layer][0][0], h, up, D_FF, D);
    for (int i = 0; i < D_FF; i++) if (up[i] < 0.0f) up[i] = 0.0f;
    matvec(&DOWN[layer][0][0], up, h, D, D_FF);
    for (int i = 0; i < D; i++) x[i] += h[i];
}

int tinylm_forward(const int *ids, int n, float *logits) {
    static float x[CTX][D];
    float h[D];

    if (n < 1 || n > CTX) return -1;
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || ids[t] >= VOCAB) return -1;
        for (int i = 0; i < D; i++) x[t][i] = TOK[ids[t]][i] + POS[t][i];
    }
    for (int l = 0; l < N_LAYERS; l++) {
        attention(l, x, n);
        for (int t = 0; t < n; t++) ffn(l, x[t]);
    }
    rmsnorm(x[n - 1], NORM_F, h);
    matvec(&TOK[0][0], h, logits, VOCAB, D);        /* output head is tied to TOK */
    return 0;
}

int tinylm_vocab(void) { return VOCAB; }
int tinylm_ctx(void) { return CTX; }

int tinylm_encode(char c) {
    for (int i = 0; i < VOCAB; i++) if (CHARS[i] == (unsigned char)c) return i;
    return -1;
}

char tinylm_decode(int id) { return (char)CHARS[id]; }
