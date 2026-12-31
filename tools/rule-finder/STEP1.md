# Rule finder, step 1: what our shaders make the 4090 do that it need not

24 December 2026, base ed51a860b (policy 11 modules), driver 620.85.2. Tools: branch t3/implementer-subagent-brief-2, tools/rule-finder.
Card time per program: mean of empty-cand5-1, noon-pkt-1 and noon-pool-1 (26.9 ms of shaders; a draw is split 60/40 pixel/mesh, 98/2 pixel/vertex, a guess).

## 1. Patterns in the driver's own machine code
programs disassembled 424 of 1910, 23.40 of 26.94 ms. Instruction counts per site: today -> with the better form, counted on isolated forms.
**"ms held" is an estimate**: card time of each program x share of its instructions that would go. Instructions are counted once each (loops do not weigh more), and fewer instructions have pointed the wrong way before.

| # | Pattern | Sites | Programs | ms of them | Instructions | ms held | Better form | Whose / how sure | Examples (program + address) |
|---|---|---:|---:|---:|---|---:|---|---|---|
| 1 | Console multiply where zero wins: compare and select | 36405 | 348 | 22.3 | 2 -> 0 | 0.51 | the card's own zero-wins multiply | known, tested apart | 915ed81e+0x2680, 2dc364df+0x1ec0 |
| 2 | Denormals flushed again: compare and x*0 | 17170 | 351 | 22.8 | 3 -> 0 | 0.47 | nothing: the card has flushed | tf-native-1 | 915ed81e+0x2710, 2dc364df+0x2c80 |
| 3 | Buffer read word by word: offset +4, +8, +12 checked each | 37991 | 331 | 21.5 | 2 -> 0 | 0.29 | one wide load, one check | tf-native-1 (wide loads) | 915ed81e+0x10c0, 2dc364df+0x1430 |
| 4 | Root table header: tag 0xb7a00000 and length | 2346 | 424 | 26.9 | 3 -> 0 | 0.27 | proven once at bind time | record interface | 915ed81e+0x2e0, 2dc364df+0x1c0 |
| 5 | Order of -0 and +0 in min and max | 8966 | 261 | 17.8 | 2 -> 0 | 0.22 | plain min and max | tf-native-1 | 915ed81e+0x29f0, 2dc364df+0x9050 |
| 6 | Half to float with integers | 2080 | 125 | 7.3 | 12 -> 3 | 0.16 | unpack behind a zero the driver cannot see | PROVEN 2^32, NaN payload by site | 19acd330+0x1ef0, 43e24028+0x1b90 |
| 7 | Float to unsigned, saturated by hand | 3673 | 313 | 20.4 | 5 -> 1 | 0.15 | one conversion | PROVEN 2^32 | 915ed81e+0x13f0, 2dc364df+0x1540 |
| 8 | Table pointer, 64-bit add with a select | 2278 | 309 | 19.8 | 3 -> 1 | 0.14 | wide unchecked load | record interface | 2dc364df+0x110, 191ecaed+0x490 |
| 9 | Descriptor address: 32-bit slot, sign extended | 6218 | 366 | 23.4 | 4 -> 2 | 0.13 | records with an address, or a 64-bit index | record interface | 915ed81e+0xde0, 2dc364df+0x300 |
| 10 | Float to signed, saturated by hand | 1671 | 151 | 12.2 | 7 -> 1 | 0.10 | one conversion | PROVEN 2^32 | 915ed81e+0x2a60, 2dc364df+0x3690 |
| 11 | Lane bit out of a mask: ballot, shift, and | 6506 | 322 | 21.6 | 2 -> 0 | 0.09 | the boolean itself | thread form | 915ed81e+0x2f40, 2dc364df+0x46f0 |
| 12 | Table entry checked: slot below 0x1fffff | 3506 | 343 | 22.0 | 2 -> 0 | 0.09 | table layout frozen, no limit needed | record interface | 915ed81e+0x17a10, 2dc364df+0x1070 |
| 13 | Buffer check: offset or 0xffffffe0 | 11947 | 275 | 16.4 | 2 -> 1 | 0.06 | min(x, limit-s)+s | PROVEN Z3 | 2dc364df+0xdda0, 191ecaed+0xbf90 |
| 14 | Buffer offset: >>2, limit by select, <<2 | 14975 | 239 | 12.9 | 2 -> 1 | 0.05 | keep the byte offset | tf-native-1 (literal offsets) | 2dc364df+0x38a0, 60aa3af5+0x2bcb0 |
| 15 | Moves under a vote of the warp | 7755 | 224 | 16.3 | 1 -> 0 | 0.05 | plain branch | thread form | 915ed81e+0x61a0, 2dc364df+0x48e0 |
| 16 | The same in uniform registers | 2400 | 95 | 6.8 | 4 -> 2 | 0.04 | as above | record interface | 915ed81e+0x540, 8bbcbda6+0x4f0 |
| 17 | Load address: base + (index, or all ones when out of range) | 1715 | 196 | 13.1 | 3 -> 1 | 0.04 | checked wide load | record interface | 915ed81e+0x790, 2dc364df+0x440 |
| 18 | Table bound: slot or 0x7ffff | 2028 | 348 | 21.8 | 2 -> 1 | 0.04 | null entry in the table | record interface | 915ed81e+0xb70, 2dc364df+0x280 |
| 19 | Normalized integer: division in three steps | 3880 | 117 | 5.5 | 3 -> 2 | 0.02 | fma(a, c1, a*c2) | PROVEN all formats | 0a2ea81c+0x4260, b7a81f5b+0x3560 |
| 20 | Point sample: size of the level, at least 1 | 830 | 88 | 8.4 | 5 -> 3 | 0.02 | umax; the half texel step folded into the add | likely, exact (power of two) | 915ed81e+0xf0d0, 191ecaed+0x101c0 |
| 21 | Lane bit test 1<<lane | 968 | 212 | 14.8 | 1 -> 0 | 0.01 | the boolean itself | thread form | 915ed81e+0x2df0, 2dc364df+0xf60 |
| 22 | Point sample: null view test | 352 | 83 | 7.6 | 2 -> 1 | 0.01 | min over the level count | to check | 915ed81e+0xf0f0, 191ecaed+0x101e0 |
| 23 | Median with constant limits: four min and max | 30 | 25 | 1.8 | 4 -> 2 | 0.00 | min(max(x, lo), hi) | PROVEN Z3 | 43e24028+0x6180, 7bdefdfd+0x1d6a0 |
| 24 | 1/x corrected by one Newton step | 807 | 188 | 12.1 | 4 -> 4 | 0.00 | none found: the console's 1/x is matched this way | no rule | 915ed81e+0x135c0, 2dc364df+0xed10 |
| 25 | Normalize: rsq of a dot product | 7494 | 301 | 19.6 | 2 -> 2 | 0.00 | already best | no rule | 915ed81e+0x5740, 2dc364df+0x2290 |
| 26 | Snorm: lower limit before the conversion | 2012 | 110 | 5.4 | 2 -> 2 | 0.00 | limit after scaling costs the same | no rule | 0a2ea81c+0x52c0, b7a81f5b+0x3930 |
| 27 | sin and cos: polynomial | 35 | 12 | 0.6 | 5 -> 5 | 0.00 | the bits of the console need it | no rule | 8c8f0165+0x7ed0, df4b2c77+0x7b40 |
| 28 | Sign swapped by a select: vcc ? -a : a | 2775 | 147 | 9.0 | 2 -> 2 | 0.00 | a ^ (c<<31) is as long | no rule | 2dc364df+0x2d10, 191ecaed+0x4bc0 |

Not 100 rows: 28 named patterns, because the tail below row 20 holds under 0.02 ms each. The raw trees are in out/sass-a.txt (machine code) and out/r1.txt (our modules, 165 programs, 17.3 ms).
Row 23 is undercounted: my pattern finds 30 sites in the machine code, while our modules hold 3,755 such medians in 614 programs.
Isolated forms are the measured part of "Instructions" for rows 6, 7, 10, 13, 19 and 23; the other rows are read off the listing.

## 2. Shapes, 400 costliest programs (23.1 ms)
| Shape | Share of our operations | What the driver leaves |
|---|---:|---|
| The same arithmetic again where the first result is visible | 6.3% | 0.7% repeated instructions inside blocks: it removes most by itself |
| Select whose other arm nobody reads | 1.3%, nine tenths from post::lower_desc | rows 8, 17 (record interface) |
| Mask that changes nothing | 0.8% | not counted |
| Phis at joins / of loops | 5.0% / 1.1% | register moves: 2.6% plain, 1.6% under a predicate |
| Empty blocks | 1.0% | nothing |
| Predicates kept in words (too few predicate registers) | - | 1.7% of instructions: set, clear, test, move |
| Vector to uniform register | - | 1.3%, mostly table addresses |
Dead stores to private variables: none found. Repeated loads of tables: 0.3% (measured by tf-native-1: 0 to 2.5% time, dropped).

## 3. Proofs
All 2^32 inputs on the card (out/prove-b.txt, prove-c.txt), Z3 (out/smt.txt, every query with a planted fault that was found), normsearch.c (every integer of 12 formats).

| Rule | Bits equal for | Condition at the site |
|---|---|---|
| Float to unsigned / signed: one conversion | all inputs, NaN and out of range too | SPIR-V leaves NaN and out of range open: (a) range proven, or (b) driver property tested at start, long form elsewhere |
| Median with constant limits lo < hi: min(max(x,lo),hi) | all x, also NaN and both zeros; the other order max(min) FAILS for NaN | constants ordered |
| Float -> half -> float: unpack behind a hidden zero | all but the payload of a NaN | payload unseen. Without the hidden zero the driver folds the round trip to x: wrong. Also a driver property |
| Half from memory: unpack | all but the payload of a NaN | payload unseen |
| Float to half towards zero: nearest, one step back | all inputs | hidden zero, as above |
| Cube major axis: 2m + 0 | all but the payload of a NaN | payload unseen, input flushed |
| Cube axis compare and sign | all inputs, ties included | inputs flushed |
| Normalized integer: fma(a, c1, a*c2) | every integer of the format | integer inside the format |
| Quad and row swizzle lane numbers | all words | constants |
| Address + offset: min(x, limit-s)+s | all inputs | none, but it does not pay: 13,071 -> 13,078 instructions in 191ecaed |

## 4. Open list (not rules)
- Conversions where the range is not proven: 19,996 unsigned and 8,242 signed sites, against 5,093 and 813 proven ones. They need the driver check of (b).
- Half round trip and rounding towards zero rest on the driver not seeing through the hidden zero: the same kind of check.
- 353 half sites and 13 cube sites where the payload of a NaN can be seen: left as they are.
- Lowest set bit of 64: proven, but not shorter in machine code.
- Point sample sizes (rows 20, 22): not proven yet.
