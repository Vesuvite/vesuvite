// normone: how far the plain a * (1/den) is from today's correctly rounded division, for every integer of each normalized format
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int32_t b(float f) { int32_t u; memcpy(&u, &f, 4); return u; }
int main(void) {
    static const struct { int den, lo, hi; } F[] = {{3, 0, 3}, {31, 0, 31}, {63, 0, 63}, {127, -128, 127}, {255, 0, 255}, {511, -512, 511}, {1023, 0, 1023}, {2047, 0, 2047}, {4095, 0, 4095}, {32767, -32768, 32767}, {65535, 0, 65535}};
    for (unsigned i = 0; i < sizeof F / sizeof *F; i++) {
        float d = F[i].den, r = 1.0f / d; int n = 0, top = 0;
        for (int a = F[i].lo; a <= F[i].hi; a++) { float q = a * r, t = fmaf(fmaf(q, -d, a), r, q); int u = abs(b(q) - b(t)); n += u != 0; if (u > top) top = u; }
        printf("den %5d: %5d of %5d values differ, by at most %d in the last digit; full scale gives %.9g\n", F[i].den, n, F[i].hi - F[i].lo + 1, top, F[i].hi * r);
    }
}
