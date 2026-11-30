### Summary across experiments

E2: bandwidth dropped from 50 to 2 Mbit/s
E3: bandwidth dropped from 50 to 2 Mbit/s

| Controller | E1 mean ms | E2 recovery (req) | E2 regret after (s) | E3 recovery (req) | E3 regret after (s) |
|---|---|---|---|---|---|
| Formula planner | 26.3 | 0 ± 0 | 0.3 | 0 ± 0 | 0.5 |
| LinUCB | 21.0 | 23 ± 24 | 2.9 | 6 ± 1 | 1.5 |
| Discounted LinUCB | 26.0 | 16 ± 4 | 28.1 | 24 ± 18 | 28.2 |
| Sliding-window LinUCB | 27.0 | 7 ± 1 | 35.4 | 8 ± 2 | 35.8 |
| LinUCB (no context) | 20.3 | never (3/3) | 76.2 | – | – |
| Discounted LinUCB (no context) | 26.1 | 150 ± 9 | 32.3 | – | – |
| Sliding-window LinUCB (no context) | 26.0 | 37 ± 2 | 37.2 | – | – |
