#ifndef TINYLM_H
#define TINYLM_H

/* Run the model on n token ids (1 <= n <= context length) and write the logits
 * for the character after the last one. Returns 0, or -1 on invalid input. */
int tinylm_forward(const int *ids, int n, float *logits);

int tinylm_vocab(void);
int tinylm_ctx(void);
int tinylm_encode(char c);   /* character -> token id, or -1 if unknown */
char tinylm_decode(int id);  /* token id -> character */

#endif
