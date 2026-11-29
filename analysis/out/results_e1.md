### E1: stable 50 Mbit/s (oracle: split 0 at 20.6 ms)

| Controller | Mean ms | Regret ms/request | On best split | Accuracy |
|---|---|---|---|---|
| fixed_k0 | 20.6 | 0.00 | 1.00 | 0.765 |
| fixed_k1 | 73.7 | 53.10 | 0.00 | 0.763 |
| fixed_k2 | 65.0 | 44.44 | 0.00 | 0.764 |
| fixed_k3 | 65.9 | 45.32 | 0.00 | 0.763 |
| fixed_k4 | 78.1 | 57.52 | 0.00 | 0.767 |
| fixed_k5 | 73.4 | 52.81 | 0.00 | 0.764 |
| formula | 26.3 | 5.68 | 0.90 | 0.766 |
| linucb | 21.0 | 0.43 | 1.00 | 0.766 |
| dlinucb | 26.0 | 5.37 | 0.89 | 0.766 |
| swlinucb | 27.0 | 6.38 | 0.89 | 0.765 |
| linucb_noctx | 20.3 | -0.28 | 1.00 | 0.765 |
| dlinucb_noctx | 26.1 | 5.49 | 0.89 | 0.766 |
| swlinucb_noctx | 26.0 | 5.39 | 0.89 | 0.766 |
