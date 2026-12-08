# Statistik data (dihitung ulang dengan split detektor)

Split: train, val. Data uji tidak dibaca.

## Ringkasan

| | train | val |
|---|---|---|
| Sekuens | 50 | 10 |
| Segmen track | 5387 | 565 |
| Kotak | 531882 | 66399 |
| Kotak bertanda ignored (%) | 4.2 | 3.7 |
| Rata-rata panjang track | 98.7 | 117.5 |
| Persentil 10 panjang | 26 | 36 |
| Persentil 25 panjang | 51 | 56 |
| Persentil 50 panjang | 71 | 96 |
| Persentil 75 panjang | 106 | 131 |
| Persentil 90 panjang | 157 | 211 |
| Track < 75 frame (%) | 51.8 | 39.1 |
| Track < 150 frame (%) | 88.1 | 81.9 |

## Sebaran panjang track (jumlah segmen)

| | train | val |
|---|---|---|
| [1,25) | 410 | 19 |
| [25,50) | 896 | 88 |
| [50,75) | 1486 | 114 |
| [75,100) | 1011 | 68 |
| [100,150) | 945 | 174 |
| [150,200) | 304 | 36 |
| [200,300) | 200 | 40 |
| [300,500) | 70 | 12 |
| [500,100000) | 65 | 14 |

## Konfigurasi H/F: persen track >= H+F dan jumlah jendela latih (geser 5)

| H | F | train % >= H+F | train jendela | val % >= H+F | val jendela |
|---|---|---|---|---|---|
| 25 | 25 | 75.8 | 61037 | 81.1 | 8331 |
| 25 | 50 | 48.2 | 43521 | 60.9 | 6300 |
| 25 | 75 | 29.4 | 32747 | 48.8 | 4688 |
| 50 | 25 | 48.2 | 43521 | 60.9 | 6300 |
| 50 | 50 | 29.4 | 32747 | 48.8 | 4688 |
| 50 | 75 | 18.7 | 26084 | 31.2 | 3486 |
| 75 | 25 | 29.4 | 32747 | 48.8 | 4688 |
| 75 | 50 | 18.7 | 26084 | 31.2 | 3486 |
| 75 | 75 | 11.9 | 21876 | 18.1 | 2789 |

## Umur track saat melintasi garis hitung

| | train | val |
|---|---|---|
| Kendaraan melintas | 4196 | 467 |
| Umur < 25 frame (%) | 33.3 | 28.9 |
| Umur < 50 frame (%) | 63.8 | 59.5 |
| Umur < 75 frame (%) | 87.0 | 73.9 |

## Percepatan nol (indikasi GT terinterpolasi linear)

| | train | val |
|---|---|---|
| Langkah percepatan nol (%, tol 0.05 px) | 80.9 | 79.7 |
| Median panjang rangkaian (langkah) | 4 | 4 |

## Per sekuens

| Split | Sekuens | Cuaca | Frame citra | Frame beranotasi | Kendaraan | Segmen | Median panjang | Garis hitung y | Kendaraan melintas |
|---|---|---|---|---|---|---|---|---|---|
| train | MVI_20011 | sunny | 664 | 664 | 53 | 53 | 151 | 167 | 43 |
| train | MVI_20032 | sunny | 437 | 437 | 9 | 9 | 193 | 235 | 6 |
| train | MVI_20033 | sunny | 784 | 784 | 25 | 25 | 229 | 270 | 21 |
| train | MVI_20034 | sunny | 800 | 800 | 47 | 47 | 193 | 187 | 36 |
| train | MVI_20035 | sunny | 800 | 800 | 65 | 65 | 187 | 235 | 57 |
| train | MVI_20051 | sunny | 906 | 906 | 51 | 51 | 175 | 203 | 39 |
| train | MVI_20052 | sunny | 694 | 694 | 43 | 43 | 151 | 175 | 36 |
| train | MVI_20061 | sunny | 800 | 800 | 48 | 48 | 202 | 182 | 28 |
| train | MVI_20063 | sunny | 800 | 800 | 29 | 29 | 221 | 172 | 16 |
| train | MVI_20064 | sunny | 800 | 800 | 50 | 50 | 280 | 167 | 34 |
| train | MVI_20065 | sunny | 1200 | 1200 | 77 | 77 | 199 | 164 | 53 |
| train | MVI_39761 | night | 1660 | 1323 | 34 | 34 | 101 | 163 | 33 |
| train | MVI_39771 | night | 570 | 570 | 27 | 27 | 126 | 171 | 20 |
| train | MVI_39811 | night | 1070 | 500 | 9 | 9 | 66 | 201 | 8 |
| train | MVI_39821 | night | 880 | 880 | 34 | 34 | 128 | 214 | 32 |
| train | MVI_39851 | night | 1420 | 1286 | 37 | 37 | 121 | 174 | 31 |
| train | MVI_40131 | cloudy | 1645 | 1645 | 67 | 67 | 171 | 287 | 60 |
| train | MVI_40141 | cloudy | 1600 | 1600 | 33 | 33 | 170 | 304 | 28 |
| train | MVI_40161 | cloudy | 1490 | 1490 | 65 | 65 | 91 | 186 | 61 |
| train | MVI_40162 | cloudy | 1765 | 1726 | 89 | 89 | 111 | 209 | 88 |
| train | MVI_40171 | cloudy | 1150 | 1150 | 44 | 44 | 71 | 196 | 32 |
| train | MVI_40172 | cloudy | 2635 | 2635 | 102 | 102 | 41 | 264 | 54 |
| train | MVI_40191 | cloudy | 2495 | 2495 | 340 | 340 | 121 | 185 | 325 |
| train | MVI_40192 | cloudy | 2195 | 2195 | 313 | 313 | 91 | 179 | 295 |
| train | MVI_40201 | cloudy | 925 | 925 | 127 | 127 | 91 | 162 | 109 |
| train | MVI_40204 | cloudy | 1225 | 1225 | 179 | 179 | 136 | 165 | 146 |
| train | MVI_40211 | cloudy | 1950 | 1923 | 215 | 215 | 31 | 187 | 78 |
| train | MVI_40212 | cloudy | 1690 | 1690 | 214 | 214 | 36 | 190 | 106 |
| train | MVI_40213 | cloudy | 1790 | 1782 | 231 | 231 | 36 | 198 | 109 |
| train | MVI_40241 | cloudy | 2320 | 2320 | 338 | 338 | 66 | 223 | 328 |
| train | MVI_40243 | cloudy | 1265 | 1265 | 173 | 173 | 61 | 265 | 164 |
| train | MVI_40244 | cloudy | 1345 | 1345 | 162 | 162 | 56 | 242 | 159 |
| train | MVI_40732 | night | 2120 | 2120 | 72 | 72 | 94 | 375 | 39 |
| train | MVI_40751 | night | 1145 | 1145 | 41 | 41 | 71 | 311 | 16 |
| train | MVI_40752 | night | 2025 | 2025 | 193 | 193 | 89 | 164 | 185 |
| train | MVI_40871 | rainy | 1720 | 1720 | 37 | 37 | 1400 | 178 | 17 |
| train | MVI_40962 | night | 1875 | 1875 | 90 | 90 | 86 | 170 | 86 |
| train | MVI_40963 | night | 1820 | 1820 | 144 | 144 | 81 | 181 | 105 |
| train | MVI_40981 | night | 1995 | 1995 | 121 | 121 | 86 | 270 | 116 |
| train | MVI_40991 | night | 1820 | 1667 | 28 | 28 | 156 | 270 | 28 |
| train | MVI_40992 | night | 2160 | 2122 | 45 | 45 | 111 | 289 | 44 |
| train | MVI_41063 | sunny | 1505 | 1505 | 167 | 167 | 66 | 203 | 117 |
| train | MVI_41073 | sunny | 1825 | 1825 | 175 | 175 | 66 | 185 | 127 |
| train | MVI_63525 | rainy | 985 | 985 | 32 | 32 | 71 | 250 | 30 |
| train | MVI_63544 | rainy | 1160 | 956 | 17 | 17 | 111 | 203 | 15 |
| train | MVI_63552 | rainy | 1150 | 1150 | 152 | 152 | 51 | 229 | 91 |
| train | MVI_63553 | rainy | 1405 | 1405 | 190 | 190 | 61 | 232 | 127 |
| train | MVI_63554 | rainy | 1445 | 1445 | 188 | 188 | 56 | 218 | 122 |
| train | MVI_63561 | rainy | 1285 | 1285 | 188 | 188 | 51 | 203 | 158 |
| train | MVI_63563 | rainy | 1390 | 1390 | 177 | 177 | 56 | 190 | 138 |
| val | MVI_20012 | sunny | 936 | 936 | 41 | 41 | 193 | 179 | 34 |
| val | MVI_20062 | sunny | 800 | 800 | 27 | 27 | 175 | 207 | 20 |
| val | MVI_39781 | night | 1865 | 1861 | 50 | 50 | 108 | 220 | 48 |
| val | MVI_39801 | night | 885 | 885 | 43 | 43 | 116 | 230 | 40 |
| val | MVI_39861 | night | 745 | 745 | 14 | 14 | 188 | 228 | 10 |
| val | MVI_39931 | cloudy | 1270 | 1082 | 27 | 27 | 141 | 186 | 18 |
| val | MVI_40152 | cloudy | 1750 | 1746 | 49 | 49 | 116 | 270 | 47 |
| val | MVI_40181 | cloudy | 1700 | 1700 | 86 | 86 | 61 | 162 | 52 |
| val | MVI_63521 | rainy | 2055 | 2055 | 90 | 90 | 131 | 164 | 88 |
| val | MVI_63562 | rainy | 1185 | 1185 | 138 | 138 | 51 | 177 | 110 |
