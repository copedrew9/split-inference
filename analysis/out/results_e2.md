### E2: bandwidth dropped from 50 to 2 Mbit/s (oracle from fixed splits 0, 1, 2, 3, 4, 5: split 0 at 19.9 ms, then split 5 at 73.6 ms)

| Controller | Before: ms | Before: on best | After: ms | After: on best | Recovery (requests) | Recovery (s) | Regret after (s) | Accuracy |
|---|---|---|---|---|---|---|---|---|
| fixed_k0 | 19.9 ± 0.2 | 1.00 | 125.1 ± 0.1 | 0.00 | never | never | 75.7 ± 0.1 | 0.765 ± 0.000 |
| fixed_k1 | 73.7 ± 0.1 | 0.00 | 886.6 ± 2.3 | 0.00 | never | never | 168.8 ± 0.0 | 0.763 ± 0.000 |
| fixed_k2 | 65.2 ± 0.2 | 0.00 | 470.8 ± 0.7 | 0.00 | never | never | 155.4 ± 0.1 | 0.764 ± 0.000 |
| fixed_k3 | 66.0 ± 0.1 | 0.00 | 269.0 ± 0.2 | 0.00 | never | never | 133.7 ± 0.1 | 0.766 ± 0.000 |
| fixed_k4 | 78.2 ± 0.3 | 0.00 | 180.6 ± 0.1 | 0.00 | never | never | 108.9 ± 0.1 | 0.766 ± 0.000 |
| fixed_k5 | 73.6 ± 0.2 | 0.00 | 73.6 ± 0.1 | 1.00 | 0 | 0.0 ± 0.0 | -0.0 ± 0.3 | 0.766 ± 0.000 |
| formula | 31.1 ± 9.8 | 0.79 ± 0.18 | 73.7 ± 0.5 | 1.00 ± 0.00 | 0 | 0.0 ± 0.0 | 0.3 ± 1.1 | 0.765 ± 0.001 |
| linucb | 20.8 ± 0.2 | 1.00 ± 0.00 | 74.8 ± 0.5 | 0.99 ± 0.01 | 23 ± 24 | 3.9 ± 2.5 | 2.9 ± 1.2 | 0.766 ± 0.000 |
| dlinucb | 25.8 ± 0.5 | 0.89 ± 0.00 | 86.9 ± 0.2 | 0.92 ± 0.00 | 16 ± 4 | 3.1 ± 0.2 | 28.1 ± 0.4 | 0.766 ± 0.000 |
| swlinucb | 26.0 ± 0.4 | 0.89 ± 0.00 | 91.4 ± 0.1 | 0.92 ± 0.00 | 7 ± 1 | 2.2 ± 0.1 | 35.4 ± 0.1 | 0.765 ± 0.000 |
| linucb_noctx | 21.1 ± 1.3 | 1.00 ± 0.00 | 125.9 ± 0.3 | 0.00 ± 0.00 | never | never | 76.2 ± 0.3 | 0.766 ± 0.000 |
| dlinucb_noctx | 25.7 ± 0.2 | 0.89 ± 0.00 | 89.4 ± 0.2 | 0.89 ± 0.00 | 150 ± 9 | 17.5 ± 0.8 | 32.3 ± 0.3 | 0.766 ± 0.000 |
| swlinucb_noctx | 26.3 ± 0.2 | 0.89 ± 0.00 | 92.5 ± 0.0 | 0.90 ± 0.00 | 37 ± 2 | 5.9 ± 0.2 | 37.2 ± 0.0 | 0.765 ± 0.000 |

Still on split 5 in the last 30 s of the before phase (where split 5 is not best): formula 2/3, linucb 0/3, dlinucb 0/3, swlinucb 0/3, linucb_noctx 0/3, dlinucb_noctx 0/3, swlinucb_noctx 0/3
