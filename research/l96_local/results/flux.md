| observable | window / degrees | decision vars | free after exact elimination | Gram blocks | sdp | certified (exact replay) | s |
|---|---|---:|---:|---|---:|---:|---:|
| energy | (w = 1, vdeg = 2) | 22 | 12 | 5 | 32.000000 | 32.000063 | 15.16 |
| energy | (w = 3, vdeg = 3) | 145 | 145 | 28 | 32.000000 | (no exact replay; numerical only) | 1.79 |
| diffsq | (w = 1, vdeg = 2) | 22 | 12 | 5 | 45.213245 | 45.213307 | 0.01 |
| diffsq | (w = 2, vdeg = 2) | 40 | 19 | 6 | 45.213244 | 45.213306 | 0.01 |
| diffsq | (w = 3, vdeg = 2) | 65 | 28 | 7 | 45.213244 | 45.213307 | 0.01 |
| diffsq | (w = 4, vdeg = 2) | 98 | 39 | 8 | 45.213244 | 45.213307 | 0.01 |
| diffsq | (w = 5, vdeg = 2) | 140 | 52 | 9 | 45.213242 | 45.213305 | 0.02 |
| diffsq | (w = 6, vdeg = 2) | 192 | 67 | 10 | 45.213243 | 45.213306 | 0.02 |
| diffsq | (w = 7, vdeg = 2) | 255 | 84 | 11 | 45.213243 | 45.213306 | 0.02 |
| diffsq | (w = 8, vdeg = 2) | 330 | 103 | 12 | 45.213242 | 45.213306 | 0.10 |
| diffsq | (w = 1, vdeg = 3) | 38 | 38 | 15 | 45.213244 | (no exact replay; numerical only) | 0.43 |
| diffsq | (w = 2, vdeg = 3) | 79 | 79 | 21 | 45.213244 | (no exact replay; numerical only) | 0.86 |
| diffsq | (w = 3, vdeg = 3) | 145 | 145 | 28 | 45.213245 | (no exact replay; numerical only) | 2.36 |
| diffsq | (w = 4, vdeg = 3) | 244 | 244 | 36 | 45.213243 | (no exact replay; numerical only) | 4.93 |
| diffsq | (w = 5, vdeg = 3) | 385 | 385 | 45 | 45.213244 | (no exact replay; numerical only) | 12.82 |
| diffsq | (w = 1, vdeg = 4) | 60 | 38 | 15 | 45.213244 | (no exact replay; numerical only) | 0.47 |
| diffsq | (w = 2, vdeg = 4) | 140 | 80 | 21 | 45.213244 | (no exact replay; numerical only) | 1.05 |
| diffsq | (w = 3, vdeg = 4) | 286 | 150 | 28 | 45.213244 | (no exact replay; numerical only) | 2.68 |
| diffsq + energy sensor | (w = 1, vdeg = 2, gdeg = 2) | 34 | 24 | 9+3+3 | 45.213246 | 45.213309 | 0.03 |
| diffsq + energy sensor | (w = 3, vdeg = 2, gdeg = 2) | 77 | 40 | 11+3+3 | 45.213244 | 45.213308 | 0.04 |
| diffsq + energy sensor | (w = 1, vdeg = 2, gdeg = 3) | 46 | 35 | 13+3+3 | 45.213245 | 45.213308 | 0.05 |
| diffsq + mean-field sensors | (w = 1, vdeg = 2, A = 1, hw = 3, jdeg = 3) | 62 | 33 | 10+3+3+3+3 | 45.213244 | (no exact replay; numerical only) | 0.31 |
| diffsq + mean-field sensors | (w = 3, vdeg = 2, A = 3, hw = 4, jdeg = 3) | 159 | 61 | 12+3+3+3+3+3+3+3+3 | 45.213244 | (no exact replay; numerical only) | 0.36 |
| diffsq + mean-field sensors | (w = 2, vdeg = 3, A = 2, hw = 3, jdeg = 4) | 172 | 172 | 39+8+8+8+8+8+8 | 45.213244 | (no exact replay; numerical only) | 9.01 |
| diffsq + mean-field sensors | (w = 3, vdeg = 3, A = 3, hw = 4, jdeg = 4) | 295 | 280 | 49+9+9+9+9+9+9+9+9 | 45.213244 | (no exact replay; numerical only) | 22.31 |

### Ring replay of the diffsq w=1 certificate (U = 45.21330748335458)

| n | method | result | s |
|---:|---|---|---:|
| 16 | exact coefficient identity (problem-format Lie) | identity holds | 0.87 |
| 64 | exact coefficient identity (problem-format Lie) | identity holds | 0.01 |
| 256 | exact coefficient identity (problem-format Lie) | identity holds | 0.03 |
| 1024 | exact coefficient identity (problem-format Lie) | identity holds | 0.23 |
| 4096 | exact coefficient identity (problem-format Lie) | identity holds | 0.91 |
| 10000 | exact rational evaluation at 2 random integer points (Schwartz–Zippel) | max defect 0.0 | 0.85 |
| 100000 | exact rational evaluation at 2 random integer points (Schwartz–Zippel) | max defect 0.0 | 9.1 |
