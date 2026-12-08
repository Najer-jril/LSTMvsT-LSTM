# Overfit satu batch

Batch 64 jendela latih (augmentasi tetap), 600 langkah Adam lr 0.003, perangkat mps. Lulus kalau loss akhir ≤ 0.02 × loss awal.

| Model | H | F | MSE awal | MSE akhir | Rasio | Lulus |
|---|---|---|---|---|---|---|
| lstm | 25 | 25 | 0.9675 | 0.001165 | 0.00120 | ya |
| lstm | 25 | 75 | 2.8896 | 0.012171 | 0.00421 | ya |
| lstm | 75 | 25 | 0.5855 | 0.001235 | 0.00211 | ya |
| lstm | 75 | 75 | 2.2384 | 0.004981 | 0.00223 | ya |
| tlstm-log | 25 | 25 | 1.1278 | 0.000930 | 0.00082 | ya |
| tlstm-log | 25 | 75 | 12.2422 | 0.014791 | 0.00121 | ya |
| tlstm-log | 75 | 25 | 1.0584 | 0.000349 | 0.00033 | ya |
| tlstm-log | 75 | 75 | 11.3713 | 0.030466 | 0.00268 | ya |
| tlstm-inv | 25 | 25 | 1.1290 | 0.000724 | 0.00064 | ya |
| tlstm-inv | 25 | 75 | 12.2465 | 0.016322 | 0.00133 | ya |
| tlstm-inv | 75 | 25 | 1.0598 | 0.000283 | 0.00027 | ya |
| tlstm-inv | 75 | 75 | 11.3794 | 0.006629 | 0.00058 | ya |
