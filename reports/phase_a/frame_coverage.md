# Frame tanpa anotasi per sekuens

a = di luar rentang XML (dipotong di semua tahap); b = ada di XML tanpa target (tetap dipakai); c = hilang di tengah rentang XML (RM1: bukan observasi GT; RM2: sekuens dipecah jadi segmen beranotasi kontigu, tracker di-reset per segmen).

| Split | Sekuens | Frame citra | Rentang XML | a | b | c | Rentang c | Segmen RM2 |
|---|---|---|---|---|---|---|---|---|
| train | MVI_39761 | 1660 | 1–1660 | 0 | 0 | 337 | 542–610, 897–1080, 1297–1380 | 4 |
| train | MVI_39811 | 1070 | 1–786 | 284 | 0 | 286 | 207–260, 342–510, 597–655, 717–720 | 5 |
| train | MVI_39851 | 1420 | 1–1420 | 0 | 0 | 134 | 162–295 | 2 |
| train | MVI_40162 | 1765 | 1–1765 | 0 | 0 | 39 | 322–360 | 2 |
| train | MVI_40211 | 1950 | 1–1950 | 0 | 0 | 27 | 222–235, 427–430, 447–455 | 4 |
| train | MVI_40213 | 1790 | 1–1790 | 0 | 0 | 8 | 1167–1170, 1287–1290 | 3 |
| train | MVI_40991 | 1820 | 1–1820 | 0 | 0 | 153 | 272–335, 1567–1655 | 3 |
| train | MVI_40992 | 2160 | 1–2160 | 0 | 0 | 38 | 487–490, 1557–1590 | 3 |
| train | MVI_63544 | 1160 | 1–1160 | 0 | 0 | 204 | 892–1095 | 2 |
| val | MVI_39781 | 1865 | 1–1865 | 0 | 0 | 4 | 337–340 | 2 |
| val | MVI_39931 | 1270 | 1–1270 | 0 | 0 | 188 | 677–835, 977–1005 | 3 |
| val | MVI_40152 | 1750 | 1–1750 | 0 | 0 | 4 | 1607–1610 | 2 |

Sekuens tanpa frame a/b/c tidak ditampilkan (semuanya 1 segmen RM2).

| Split | Frame citra | a | b | c |
|---|---|---|---|---|
| train | 70600 | 284 | 0 | 1226 |
| val | 13191 | 0 | 0 | 196 |
