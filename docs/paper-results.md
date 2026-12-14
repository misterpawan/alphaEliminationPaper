# Results from the paper

These tables come from the [Alpha Elimination manuscript](https://arxiv.org/abs/2310.09852).
For the smaller experiment you can run in this repository, see the [reproduction guide](../README.md#reproduce-the-bundled-results).

## Total nonzeros in L and U

| Matrix | Naive LU | ColAMD | SymAMD | SymRCM | Alpha Elimination |
| --- | ---: | ---: | ---: | ---: | ---: |
| `west0479` | 16358 | 4475 | 4510 | 4352 | **3592** |
| `mbeause` | 166577 | 126077 | NA | NA | **94859** |
| `tomography` | 108444 | 41982 | NA | NA | **35690** |
| `Trefethen_500` | 169618 | 150344 | 153170 | 119672 | **94632** |
| `olm500` | 3984 | **3070** | **3070** | **3070** | **3070** |
| `Erdos991` | 61857 | 4255 | 4287 | 4372 | **3584** |
| `rbsb480` | 192928 | 63783 | NA | NA | **55185** |
| `ex27` | 122464 | 104292 | NA | NA | **63948** |
| `m_t1` | 9789931 | 9318461 | 8540363 | 8185236 | **7398266** |
| `Emilia_923` | 5.67E08 | 4.49E08 | 4.29E08 | 4.56E08 | **3.9E08** |
| `tx2010` | 1.48E10 | 3.83E09 | 2.34E09 | 2.44E09 | **1.3E09** |
| `boneS10` | 3.98E08 | 1.89E08 | NA | NA | **1.1E08** |
| `PFlow_742` | 1.98E08 | 9.20E07 | 8.43E07 | 8.92E07 | **8.3E07** |
| `Hardesty1` | 6.03E08 | 5.91E08 | 5.90E08 | 5.92E08 | **4.9E08** |
| `vas_stokes_4M` | 1.35E09 | 8.71E08 | NA | NA | **5.9E08** |
| `stokes` | 9.78E10 | 6.42E10 | NA | NA | **3.9E10** |

The authors report these reductions in factor nonzeros.

- Up to `61.5%` fewer non-zeros than naive LU on large matrices.
- Up to `39.9%` fewer non-zeros than the best heuristic baselines.

The paper also reports the following LU-time comparisons after reordering on representative matrices.

| Matrix | Naive LU (s) | ColAMD (s) | SymAMD (s) | SymRCM (s) | Alpha Elimination (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mbeause` | 0.0326 | 0.0319 | NA | NA | **0.0302** |
| `tomography` | 0.0425 | 0.0394 | NA | NA | **0.0286** |
| `Trefethen_500` | 0.0498 | 0.0419 | 0.0392 | 0.0347 | **0.0302** |
| `m_t1` | 5.8790 | 4.7894 | 4.1321 | 3.7031 | **3.2820** |
| `tx2010` | 24.3018 | 15.7040 | 14.5840 | 15.6194 | **12.9365** |
