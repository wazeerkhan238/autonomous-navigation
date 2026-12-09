# Autonomous Navigation and Control

2D simulation of a car-like vehicle that plans a route around obstacles, localises itself with an EKF and follows the path with Pure Pursuit or Stanley control. I tested it with a crossing obstacle, doubled sensor noise and a 13-second GPS outage.

![Planning and tracking](outputs/planning_and_controller_comparison.png)

## How it works

- **Map and planning:** occupancy grid with 4 static obstacle regions; A* on an inflated grid gives a 91 m route from (5, 5) to (75, 55) m
- **Vehicle:** kinematic bicycle (Ackermann) model, 2.7 m wheelbase, 6 m/s cruise speed
- **Localisation:** EKF fusing 1 Hz GPS (σ = 1.5 m), wheel speed and steering angle
- **Tracking:** Pure Pursuit or Stanley steering with curvature-based speed limits
- **Behaviour:** yields to a crossing obstacle, emergency braking, slows down when the EKF position uncertainty grows, stops using the distance left along the path

Settings were tuned on 10 seeds; the results below use 20 different seeds.

## Results

160 runs (4 scenarios x 2 controllers x 20 seeds):

| Scenario | Success | Cross-track RMSE (m) | EKF error (m) | Raw GPS error (m) |
|---|---:|---:|---:|---:|
| Nominal | 40/40 | 0.82 / 0.92 | 0.97 | 2.11 |
| Crossing obstacle | 38/40 | 0.74 / 0.88 | 0.90 | 2.12 |
| Doubled sensor noise | 36/40 | 1.11 / 1.34 | 1.36 | 4.22 |
| 13 s GPS outage | 40/40 | 1.38 / 1.67 | 1.52 | 2.16 |

Cross-track RMSE is given as Pure Pursuit / Stanley.

- Overall 154/160 successful runs (96%) and no collisions
- All 40 GPS-outage runs reached the goal; the vehicle slows down while dead reckoning and recovers when GPS returns
- The 6 failures stopped 3.0-4.6 m from the goal (4 of them with doubled sensor noise)
- The EKF was more accurate than raw GPS in every run without an outage
- In the crossing scenario the vehicle yielded for about 7 s on average

![Robustness](outputs/robustness_benchmark.png)

## Run it

```bash
pip install -r requirements.txt
python autonomous_navigation.py     # ~15 s, results go to outputs/
```

Or open `autonomous_navigation.ipynb` in Google Colab.

## Files

| File | Contents |
|---|---|
| `autonomous_navigation.py` | map, A*, vehicle model, EKF, controllers, scenarios, plots |
| `autonomous_navigation.ipynb` | notebook with results |
| `outputs/` | per-run metrics, summary table, figures |
| `report/` | short project report (PDF) |

The full time series (`navigation_timeseries_all_runs.csv`, ~23 MB) is not committed; running the script recreates it.

## Limitations

- 2D kinematic model, no tyre dynamics
- Obstacle positions come straight from the simulation (no camera/lidar perception)

## Copyright

© Wazeer Ahmed Khan. All rights reserved. See [LICENSE](LICENSE).
