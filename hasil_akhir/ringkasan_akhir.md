# Ringkasan evaluasi akhir

Dibuat dari `metrik_lengkap.csv` (`evaluasi_akhir.py`). RL = rata-rata 3 seed. "retuned" = PID disetel ulang untuk Ender-3 V2, frekuensi shaper dari loop tertutupnya.

## 1. Kondisi normal: galat kontur maks / getaran sisa (mm)

| Lintasan | PID+FF | ZV | ZVD | PID+FF (retuned) | ZV (retuned) | ZVD (retuned) | MPC+KF | RL+KF |
|---|---|---|---|---|---|---|---|---|
| Persegi, 0,18 m/s | 0.295 / 0.093 | 0.158 / 0.043 | 0.114 / 0.016 | 0.240 / 0.053 | 0.126 / 0.008 | 0.199 / 0.006 | 0.023 / 0.003 | 0.020 / 0.011 |
| Persegi, 0,40 m/s | 1.342 / 0.383 | 0.529 / 0.225 | 0.920 / 0.110 | 1.414 / 0.339 | 0.553 / 0.021 | 1.256 / 0.011 | 0.107 / 0.003 | 0.077 / 0.011 |
| Zigzag, 0,40 m/s | 0.919 / 0.066 | 0.592 / 0.008 | 1.045 / 0.004 | 1.702 / 0.122 | 0.296 / 0.006 | 0.947 / 0.006 | 0.100 / 0.003 | 0.112 / 0.013 |
| Lingkaran | 0.116 / 0.110 | 0.737 / 0.049 | 1.514 / 0.017 | 0.111 / 0.056 | 0.427 / 0.007 | 0.881 / 0.007 | 0.005 / 0.003 | 0.032 / 0.012 |

## 2. Sembilan kondisi (massa 0,7/1/1,3 x kekakuan 0,8/1/1,2): galat kontur maks, median / terburuk (mm)

| Lintasan | PID+FF | ZV | ZVD | PID+FF (retuned) | ZV (retuned) | ZVD (retuned) | MPC+KF | RL+KF |
|---|---|---|---|---|---|---|---|---|
| Persegi, 0,18 m/s | 0.326 / 0.995 | 0.277 / 0.678 | 0.334 / 0.442 | 0.240 / 0.764 | 0.147 / 0.186 | 0.199 / 0.272 | 0.050 / 0.340 | 0.047 / 0.248 |
| Persegi, 0,40 m/s | 1.445 / 2.981 | 0.903 / 2.074 | 1.052 / 1.613 | 1.414 / 2.958 | 0.694 / 1.093 | 1.256 / 1.549 | 0.420 / 1.324 | 0.334 / 1.272 |
| Zigzag, 0,40 m/s | 1.073 / 1.493 | 0.707 / 0.946 | 1.045 / 1.161 | 1.702 / 2.037 | 0.385 / 1.021 | 0.947 / 1.238 | 0.370 / 0.827 | 0.526 / 1.017 |
| Lingkaran | 0.132 / 0.406 | 0.737 / 0.859 | 1.514 / 1.647 | 0.111 / 0.289 | 0.427 / 0.512 | 0.881 / 0.965 | 0.066 / 0.151 | 0.058 / 0.120 |

Terbaik dari 36 uji (4 lintasan x 9 kondisi): tanpa setelan ulang, MPC atau RL terbaik di 36. Dengan setelan ulang, 24 MPC/RL dan 12 klasik.

## 3. Catatan

- Redaman 0,5-1,5 kali hampir tidak mengubah PID, ZV, ZVD, dan MPC (paling besar 0,06 mm), sehingga 27 plant setara dengan 9 kondisi. RL lebih peka di beberapa titik (sampai 0,7 mm).
- RMSE memakai pasangan waktu yang sejajar. Versi sebelumnya bergeser 1 ms sehingga RMSE MPC dan RL tampak sekitar 0,36 mm.
- Domain randomization: selisih galat kontur rata-rata paling besar sekitar 0,05 mm dan arahnya berbeda antarlintasan.
- Waktu hitung satu proses (`waktu_komputasi.py`, CPU cloud): MPC 0,08 ms per 1 ms, RL 0,19 ms per 2 ms (0,65 ms lewat Stable-Baselines3).
