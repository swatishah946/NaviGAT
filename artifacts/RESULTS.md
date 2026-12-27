# Results on IMUWiFine (OPPO walks)

- NaviGAT: 3.24 m average error with all sensors, 3.97 m after 5 s without Wi-Fi (29 test walks, all recorded after the last training walk).
- One prediction takes 1.7 ms (p95) on one CPU thread, model only.
- all sensors, against Always guess the centre: NaviGAT better (difference -15.16 m, 95% interval -16.20 to -14.12).
- Wi-Fi off 5 s, against Always guess the centre: NaviGAT better (difference -14.42 m, 95% interval -15.50 to -13.34).
- all sensors, against kNN on Wi-Fi: NaviGAT better (difference -1.84 m, 95% interval -2.22 to -1.47).
- Wi-Fi off 5 s, against kNN on Wi-Fi: NaviGAT better (difference -2.12 m, 95% interval -2.49 to -1.75).
- all sensors, against LightGBM: NaviGAT better (difference -0.86 m, 95% interval -1.28 to -0.44).
- Wi-Fi off 5 s, against LightGBM: NaviGAT better (difference -1.32 m, 95% interval -1.80 to -0.87).
- all sensors, against GRU + failure training: rival better (difference +0.21 m, 95% interval +0.10 to +0.31).
- Wi-Fi off 5 s, against GRU + failure training: rival better (difference +0.32 m, 95% interval +0.19 to +0.42).
- all sensors, against Graph, no time links: NaviGAT better (difference -0.57 m, 95% interval -0.79 to -0.37).
- Wi-Fi off 5 s, against Graph, no time links: NaviGAT better (difference -17.17 m, 95% interval -18.26 to -16.09).
- all sensors, against + time links: rival better (difference +0.38 m, 95% interval +0.25 to +0.52).
- Wi-Fi off 5 s, against + time links: NaviGAT better (difference -0.64 m, 95% interval -0.90 to -0.36).

Our train/test split differs from the paper's, so these numbers cannot be compared directly with its 1.1 m.
