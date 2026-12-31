// normsearch: for each normalized format, a shorter form of a/den that gives the bits of today's three-step division for every integer of the format.
// One operation: a*c. Two operations: fma(a, c1, a*c2) with c1 = 1/den rounded and c2 the rest of 1/den.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t b(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float today(float a, float den) { float r = 1.0f / den, q = a * r; return fmaf(fmaf(q, -den, a), r, q); }
int main(void) {
    static const struct { int den, lo, hi; } F[] = {{1, 0, 1}, {3, 0, 3}, {31, 0, 31}, {63, 0, 63}, {127, -128, 127}, {255, 0, 255}, {511, -512, 511}, {1023, 0, 1023}, {2047, 0, 2047}, {4095, 0, 4095}, {32767, -32768, 32767}, {65535, 0, 65535}};
    for (unsigned i = 0; i < sizeof F / sizeof *F; i++) {
        float den = F[i].den, c0 = 1.0f / den; int one = 0; float best = 0;
        for (int u = -256; u <= 256 && !one; u++) {
            uint32_t w = b(c0) + u; float c; memcpy(&c, &w, 4); int ok = 1;
            for (int a = F[i].lo; a <= F[i].hi && ok; a++) ok = b((float)a * c) == b(today(a, den));
            if (ok) { one = 1; best = c; }
        }
        int two = 0, right = 0; float c2 = (float)(1.0 / den - (double)c0);
        for (int a = F[i].lo; a <= F[i].hi; a++) { two += b(fmaf(a, c0, (float)a * c2)) != b(today(a, den)); right += b(today(a, den)) != b((float)((double)a / den)); }
        printf("den %5d  one multiply: %s %a   two operations (c1 %a, c2 %a): %d of %d differ   today against true rounding: %d\n", F[i].den, one ? "yes" : "no", best, c0, c2, two, F[i].hi - F[i].lo + 1, right);
    }
}
