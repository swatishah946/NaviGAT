# NaviGAT: finding a phone indoors when Wi-Fi drops out

GPS is weak inside buildings, so phones use Wi-Fi to work out where they are. NaviGAT combines Wi-Fi with the phone's motion and magnetic sensors, and is trained to cope when one of them fails.

Live dashboard: https://navigat.onrender.com


![Demo: a walk replayed with Wi-Fi switched off](docs/demo.png)

## Results
Average error in metres on 29 test walks, all recorded after the last training walk. Neural models are averaged over 3 runs. Brackets show 95% intervals.

| Model | All sensors | 5 s without Wi-Fi |
|---|---|---|
| Always guess the centre | 18.40 [17.29, 19.46] | 18.40 [17.29, 19.46] |
| kNN on Wi-Fi | 5.08 [4.61, 5.54] | 6.09 [5.64, 6.54] |
| LightGBM | 4.10 [3.51, 4.72] | 5.30 [4.65, 5.97] |
| Graph, no time links | 3.81 [3.38, 4.24] | 21.15 [20.22, 22.09] |
| Graph + time links | **2.86** [2.55, 3.17] | 4.61 [4.21, 4.99] |
| Graph + time links + failure training (NaviGAT) | 3.24 [2.95, 3.56] | 3.97 [3.63, 4.34] |
| GRU + failure training | 3.03 [2.74, 3.36] | **3.65** [3.32, 4.02] |

**What we learned**
- NaviGAT beats kNN and LightGBM, with and without Wi-Fi.
- **A simpler GRU is slightly better than NaviGAT** (0.2 m with all sensors, 0.3 m after losing Wi-Fi). The graph was not needed for this task.
- Seeing past seconds and training with failures matter more than the choice of network. Failure training cuts the error after losing Wi-Fi from 4.61 to 3.97 m, but costs 0.38 m when everything works.
- Motion sensors barely helped. Switching them off did not make NaviGAT worse. The magnetic sensor did help.
- After 10 seconds with no Wi-Fi, no method is usable (15 m or more).

NaviGAT finds the right floor 97% of the time. One prediction takes 1.7 ms (p95, one CPU thread, model only).

![Error after Wi-Fi drops](docs/fig_wifi_loss.png)

## How it works
1. Each second becomes three small vectors: Wi-Fi, motion and magnetic field.
2. Ten seconds make a graph of 30 nodes (10 seconds x 3 sensors).
3. Graph attention passes messages between sensors in the same second, and from past to present. Never from the future.
4. The model weighs the sensors that still work and predicts x, y and height.
5. In training, half the examples lose a sensor on purpose.

It is compared with: always guessing the centre, kNN, LightGBM and a GRU.

## Data
[IMUWiFine](https://huggingface.co/datasets/issai/IMUWiFine), Nurpeiissov et al., IEEE/SICE SII 2022, CC BY 4.0. We use the OPPO phone's walks.

In the ready-made OPPO CSV we opened, the Wi-Fi columns were all zero. So each walk is rebuilt from the phone's own recording (Wi-Fi and raw motion) and a second CSV (cleaned position), joined on time. That CSV has motion too, but smoothed so much that footsteps disappear, so it isn't used. The code checks that the two clocks match.
 Whole walks go to one split only. 10 walks from the dataset's `train` folder are held out for validation and the rest are used for training. The 29 test walks come from the dataset's `val` folder.

**Limits:** one building and one phone model. Positions between reference points were filled in by the dataset's authors. Our split differs from the paper's, so its 1.1 m is not directly comparable.

## Train (Google Colab)
1. Open `notebooks/NaviGAT_IMUWiFine.ipynb` in Colab.
2. Runtime > Change runtime type > T4 GPU. Then Runtime > Run all.
3. It downloads `artifacts.zip`. Unzip its contents into `artifacts/`. The trained model is already included, so this is only needed to retrain.

## Run the demo (Windows)
```
py -m pip install -r requirements-service.txt
py -m uvicorn service.app:app
```
Open http://localhost:8000. API docs are at http://localhost:8000/docs.

With Docker: `docker build -t navigat .` then `docker run -p 8000:8000 navigat`

## Test
```
py -m pip install -r requirements.txt
py -m pytest
```
The tests make small fake walks, so no download is needed.

## Files
| File | What it does |
|---|---|
| `navigat/features.py` | Raw readings to per-second features. Shared by training and the service |
| `navigat/data.py` | Joining Wi-Fi and position on time, checks, splits, sensor failures |
| `navigat/models.py` | Graph layer, NaviGAT, GRU |
| `navigat/train.py` | Baselines, training, confidence intervals |
| `service/` | FastAPI service and map demo |
| `tests/` | Checks for leaks, wrong data and bad input |
