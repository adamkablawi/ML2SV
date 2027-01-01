/* Usage: tinylm [prompt] [characters] [temperature] [seed]
 * Temperature 0 always picks the most likely character. */
#include "tinylm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int sample(const float *logits, int n, float temperature) {
    int best = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    if (temperature <= 0.0f) return best;

    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += exp((logits[i] - logits[best]) / temperature);
    double r = rand() / (RAND_MAX + 1.0) * sum;
    for (int i = 0; i < n; i++) {
        r -= exp((logits[i] - logits[best]) / temperature);
        if (r < 0.0) return i;
    }
    return best;
}

int main(int argc, char **argv) {
    const char *prompt = argc > 1 ? argv[1] : "\n";
    int count = argc > 2 ? atoi(argv[2]) : 300;
    float temperature = argc > 3 ? (float)atof(argv[3]) : 0.8f;
    srand(argc > 4 ? (unsigned)atoi(argv[4]) : (unsigned)time(NULL));
    if (count < 0) count = 0;

    int vocab = tinylm_vocab(), ctx = tinylm_ctx(), n = 0;
    int *ids = malloc((strlen(prompt) + (size_t)count + 1) * sizeof *ids);
    float *logits = malloc((size_t)vocab * sizeof *logits);
    if (!ids || !logits) return 1;

    for (const char *p = prompt; *p; p++) {
        int id = tinylm_encode(*p);
        if (id >= 0) ids[n++] = id;                 /* skip unknown characters */
    }
    if (n == 0) ids[n++] = tinylm_encode('\n');
    for (int i = 0; i < n; i++) putchar(tinylm_decode(ids[i]));

    for (int i = 0; i < count; i++) {
        int start = n > ctx ? n - ctx : 0;          /* keep the last ctx characters */
        if (tinylm_forward(ids + start, n - start, logits)) return 1;
        ids[n] = sample(logits, vocab, temperature);
        putchar(tinylm_decode(ids[n++]));
        fflush(stdout);
    }
    putchar('\n');
    free(ids);
    free(logits);
    return 0;
}
