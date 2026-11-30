### E3: bandwidth dropped from 50 to 2 Mbit/s (oracle from fixed splits 0, 5: split 5 at 73.3 ms, then split 5 at 73.3 ms)

| Controller | Before: ms | Before: on best | After: ms | After: on best | Recovery (requests) | Recovery (s) | Regret after (s) | Accuracy |
|---|---|---|---|---|---|---|---|---|
| fixed_k0 | 1684.4 ± 2875.8 | 0.00 | 664.2 ± 932.3 | 0.00 | never | never | 126.3 ± 85.5 | 0.657 ± 0.188 |
| fixed_k5 | 73.3 ± 0.1 | 1.00 | 73.3 ± 0.2 | 1.00 | 0 | 0.0 ± 0.0 | -0.0 ± 0.4 | 0.766 ± 0.000 |
| formula | 27.5 ± 1.7 | 0.00 | 73.5 ± 0.1 | 1.00 ± 0.00 | 0 | 0.0 ± 0.1 | 0.5 ± 0.3 | 0.766 ± 0.000 |
| linucb | 27.0 ± 0.6 | 0.00 ± 0.00 | 73.9 ± 0.3 | 1.00 ± 0.00 | 6 ± 1 | 2.1 ± 0.1 | 1.5 ± 0.6 | 0.765 ± 0.000 |
| dlinucb | 28.5 ± 0.3 | 0.02 ± 0.00 | 86.4 ± 0.1 | 0.92 ± 0.00 | 24 ± 18 | 3.7 ± 1.5 | 28.2 ± 0.9 | 0.765 ± 0.000 |
| swlinucb | 29.4 ± 0.6 | 0.02 ± 0.00 | 91.3 ± 0.2 | 0.91 ± 0.00 | 8 ± 2 | 2.3 ± 0.2 | 35.8 ± 0.3 | 0.765 ± 0.000 |
