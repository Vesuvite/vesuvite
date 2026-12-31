# Rules by how equal they are (24 Dec, 13:35), driver 620.85.2
Compared with our compiler's form of today, all 2^32 inputs on the card or Z3. Sites and ms: all 1,544 programs, 26.9 ms. "Held" = estimate from instruction counts of whole programs in the game's compile path (persite.py), not a time.

## A, bit-equal
| Rule | Sites | Programs | ms of them | Held ms | Needs |
|---|---:|---:|---:|---:|---|
| Float to unsigned, range proven | 5,093 | 615 | 10.3 | 0.04 | nothing |
| Float to unsigned, range open | 19,996 | 1,059 | 20.5 | 0.23 | driver check |
| Float to signed, range proven | 813 | 244 | 3.2 | 0.02 | nothing |
| Float to signed, range open | 8,242 | 564 | 12.7 | 0.16 | driver check |
| Half made from a float, widened again | 8,614 | 479 | 7.0 | 0.11 | driver check, NaN payload unseen |
| Cube faces (compare, sign, major axis) | 22,696 | 317 | 3.8 | 0.07 | inputs flushed; major axis: NaN payload unseen |
| Normalized integer, two operations | 840 | 514 | 5.9 | 0.05 | integer inside the format |
| Median with constant limits | 3,755 | 614 | 11.9 | 0.01 | direct comparison behind other clamps still queued |
| Quad and row swizzle lanes | 7,612 | - | - | 0.00 | drop: the driver does it already |
| Address plus offset | 28,354 | 1,080 | 16.3 | 0.00 | drop: no gain |

## B, last digit only
| Rule | Difference | Sites | Held ms |
|---|---|---:|---:|
| Normalized integer, one multiply | at most 1 in the last digit; 0 and full scale exact. unorm8 126 of 256 values, unorm16 512 of 65,536, snorm16 1,536 of 65,536 | 840 | about 0.09 instead of 0.05 |

## C, stays out
| Form | Why |
|---|---|
| Half round trip as plain conversions | the driver drops the rounding: up to 1/4096 off, and no infinity above 65,520 |
| Median as max(min(x,hi),lo) | NaN gives the upper limit instead of the lower |
| Half (353 sites) and cube major axis (13 sites) where a reader sees the NaN payload | NaN bits change |
| 1/x of the integer division without our Newton step (807 sites in 424 programs, 0.03 ms) | feeds integer quotients; not proven |
