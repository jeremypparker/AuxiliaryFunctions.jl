
### Global energy sensor: V = n g(E/n) + Σ S^i v_b + v_h, head cap 2nε ≥ |y_head|² (quartic)

| model | n | sdp | certified (exact replay) | U/n | bulk c per site | full quad | full quartic | Gram blocks | s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| g quad, bulk quad w=1, head lin on 5, no cap | 8 | 187.75000 | 187.75019 | 23.4687 | 49.2907 | 174.68 | 127.73 | 9+3+3+23+10+10 | 12.43 |
| g quad, bulk quad w=1, head lin on 5, cap | 8 | 144.61327 | 144.62766 | 18.0767 | 44239.1977 | 174.68 | 127.73 | 9+3+3+92+13+13+13 | 193.20 |
| g quad, bulk quad w=1, head quad on 5, cap | 8 | 133.13276 | 133.26577 | 16.6416 | 164503.0164 | 174.68 | 127.73 | 9+3+3+92+13+13+13 | 172.27 |
| g quad, bulk quad w=1, head lin on 5, no cap | 16 | 333.80749 | 333.81083 | 20.8630 | 17.0053 | 316.24 | 223.83 | 9+3+3+23+10+10 | 0.43 |
| g quad, bulk quad w=1, head lin on 5, cap | 16 | 333.80750 | 333.84088 | 20.8630 | 17.0066 | 316.24 | 223.83 | 9+3+3+92+13+13+13 | 92.03 |
| g quad, bulk quad w=1, head quad on 5, cap | 16 | 321.03712 | 321.06922 | 20.0648 | 16.1499 | 316.24 | 223.83 | 9+3+3+92+13+13+13 | 108.23 |
| g quad, bulk quad w=1, head lin on 5, no cap | 64 | 1053.70513 | 1053.71566 | 16.4641 | 14.1599 | 1007.99 |  | 9+3+3+23+10+10 | 0.41 |
| g quad, bulk quad w=1, head lin on 5, cap | 64 | 1053.70513 | 1053.81049 | 16.4641 | 14.1614 | 1007.99 |  | 9+3+3+92+13+13+13 | 95.66 |
| g quad, bulk quad w=1, head quad on 5, cap | 64 | 1043.17938 | 1043.28367 | 16.2997 | 14.0868 | 1007.99 |  | 9+3+3+92+13+13+13 | 98.34 |
| g quad, bulk quad w=1, head lin on 5, no cap | 1024 | 13775.48763 | 13775.62538 | 13.4526 | 13.0280 |  |  | 9+3+3+23+10+10 | 0.52 |
| g quad, bulk quad w=1, head lin on 5, cap | 1024 | 13775.48740 | replay failed | 13.4526 |  |  |  | 9+3+3+92+13+13+13 | 154.33 |
| g quad, bulk quad w=1, head quad on 5, cap | 1024 | 13766.55364 | 13780.27373 | 13.4439 | 13.0334 |  |  | 9+3+3+92+13+13+13 | 160.42 |
| g quad, bulk quad w=1, head lin on 5, no cap | 100000 | 1272056.06190 | 1272183.14657 | 12.7206 | 12.6821 |  |  | 9+3+3+23+10+10 | 0.62 |
| g quad, bulk quad w=1, head lin on 5, cap | 100000 | 49206.87952 | replay failed | 0.4921 |  |  |  | 9+3+3+92+13+13+13 | 243.46 |
| g quad, bulk quad w=1, head quad on 5, cap | 100000 | 76090.26688 | replay failed | 0.7609 |  |  |  | 9+3+3+92+13+13+13 | 308.63 |

The capped n = 100000 solves did not replay. Their SDP outputs are uncertified solver iterates and give no bound.
