# RoadML Split Summary (Phase b)

All splits are leakage-free (dHash Hamming <= 4 clusters kept intact within one split).
All India subsets are strictly nested and drawn only from `india_train_full`.

- Skipped invalid/zero-area boxes — **India:** 0 | **Japan:** 1

| Split / Subset | Images | Background % | D00 | D10 | D20 | D40 | Total Boxes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `japan_train` | 9,456 | 24.8% | 3,634 | 3,547 | 5,580 | 2,004 | 14,765 |
| `japan_val` | 1,050 | 24.8% | 415 | 432 | 618 | 239 | 1,704 |
| `india_train_full` | 5,394 | 57.2% | 1,152 | 44 | 1,458 | 2,322 | 4,976 |
| `india_val` | 770 | 56.9% | 175 | 6 | 207 | 326 | 714 |
| `india_test` | 1,542 | 62.1% | 228 | 18 | 356 | 539 | 1,141 |
| `india_100_s42` | 100 | 68.0% | 10 | 0 | 14 | 52 | 76 |
| `india_500_s42` | 500 | 62.2% | 94 | 2 | 114 | 208 | 418 |
| `india_1000_s42` | 1,000 | 58.8% | 196 | 5 | 261 | 445 | 907 |
| `india_100_s101` | 100 | 60.0% | 14 | 0 | 22 | 56 | 92 |
| `india_500_s101` | 500 | 55.4% | 97 | 7 | 139 | 224 | 467 |
| `india_100_s202` | 100 | 56.0% | 15 | 0 | 25 | 43 | 83 |
| `india_500_s202` | 500 | 55.2% | 104 | 3 | 148 | 234 | 489 |
