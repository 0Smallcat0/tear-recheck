# Compensating a weak arm: scale all six axes together

[TeAR](https://github.com/somsagar07/TeAR-Telemetry-Aware-Action-Rectification) corrects the commands of a frozen robot policy when heat, current or low voltage weakens the arm. Its training targets, and the inverse it is compared with, divide each command by the remaining capacity and cut every axis at its limit. Scaling all six motion axes by one common factor instead raises success from 43.3% to 59.8% for TeAR and from 38.8% to 61.2% for the inverse. Both improve on every one of 16 capacity curves. TeAR itself stays as released; only its training targets change.

![Success rate with each axis cut at its limit and with all six axes scaled together, on new and on the paper's capacity curves](figure.png)

*Mean over Lift, Can and Square; one dot per capacity curve.*

## Results

The method is from S. Sagar and R. Senanayake, "Test-Time Adaptation of Manipulation Policies Under Actuator Degradation" ([arXiv 2609.36182](https://arxiv.org/abs/2609.36182)). This is an independent test with its released code at commit `d5bd21f` and its protocol for a wrong capacity model (`experiments/mismatch/protocol.py`), in simulation: conditions `hot`, `T_mod`, `TC_mod` and `TCV_mod`, and robomimic's released low-dimensional policies for Lift, Can and Square. The arm follows one of 16 capacity curves: the paper's eight, and eight new ones from the same sampler. Every method starts from the same simulator states.

| Success rate | All 16 curves | 8 new curves | Paper's 8 curves | Lift | Can | Square |
|---|---|---|---|---|---|---|
| No correction (frozen policy) | 55.2% | 69.2% | 41.3% | 75.2% | 57.1% | 33.4% |
| Inverse, assumed capacity, released | 38.8% | 39.2% | 38.3% | 75.1% | 11.2% | 29.9% |
| **Inverse, assumed capacity, scaled together** | **61.2%** | **68.8%** | **53.6%** | **84.8%** | **63.6%** | **35.1%** |
| TeAR, released targets | 43.3% | 45.6% | 41.0% | 78.2% | 18.0% | 33.7% |
| TeAR, released targets with the capacity values of the simulator | 44.2% | 47.6% | 40.8% | 78.7% | 21.9% | 32.1% |
| **TeAR, scaled targets** | **59.8%** | **67.1%** | **52.5%** | **82.8%** | **62.6%** | **34.1%** |
| Inverse, true capacity, released | 57.5% | 66.9% | 48.2% | 86.8% | 36.7% | 49.2% |
| Inverse, true capacity, scaled together | 70.3% | 79.0% | 61.6% | 90.2% | 72.7% | 48.0% |

2,880 episodes per method; TeAR three times that, from three training seeds.

**Main test: the eight new curves** (exact sign-flip test over curves, smallest possible p = 0.008; 95% bootstrap intervals over curves). The common factor was chosen in a trial run on the paper's eight curves, so those are reported separately.

- Inverse with the assumed capacity: +29.5 points [24.1, 34.4], p = 0.008.
- TeAR: +21.5 points [16.5, 25.3], p = 0.008. The three trainings with the released targets reach 42.2%, 43.6% and 44.1% over all curves, the three with the new targets 59.1%, 61.8% and 58.6%.
- Inverse with the true capacity: +12.2 points [6.7, 19.2], p = 0.008.
- **It is the proportion of the axes, not the lower speed.** The released inverse, shrunk at every step to the length of the scaled command, reaches 39.8%.
- **It is the scaling, not the capacity values.** The released targets take the capacity per joint, the scaled ones as in the simulator. With the simulator's values and each axis cut, TeAR reaches 44.2%; scaling adds +19.5 points on the new curves [15.0, 23.0], p = 0.008.
- **It holds with the paper's input noise.** The Can adapter of the paper was trained with noise on its inputs. With that noise, three trainings each, Can goes from 20.8% to 57.1%, better on all 16 curves.
- With a healthy arm no method changes the result (91.1% for all).

**Against no correction the result is split.** The plan asked the scaled inverse to beat both the released inverse and the frozen policy. It beats the frozen policy on the paper's eight curves (+12.3 points, p = 0.04) and ties on the eight new ones (-0.4 points, p = 0.94), where the arm is stronger than assumed. By remaining capacity:

| True capacity of the arm | No correction | Released inverse | Scaled inverse | TeAR, released targets | TeAR, scaled targets |
|---|---|---|---|---|---|
| below 30% | 14.2% | 30.2% | 37.6% | 29.6% | 36.0% |
| 30-60% | 56.7% | 44.5% | 69.4% | 46.7% | 68.0% |
| above 60% | 87.1% | 39.8% | 71.7% | 51.0% | 70.5% |

Where the arm is barely weakened, correcting for a capacity that is assumed too low does harm, with either version. Knowing the true capacity removes this: scaled, it beats the frozen policy on the new curves as well (+9.9 points, p = 0.008).

## Why cutting each axis hurts

Say the policy asks for a move of 0.6 to the right and a turn of 0.2, and the assumed capacity is 0.4. The division gives 1.5 and 0.5. Cut at 1, the command becomes 1.0 and 0.5: the gripper now turns half as fast as it moves instead of a third, and move and turn no longer end together. A common factor gives 1.0 and 0.33, the motion the policy asked for, only slower.

The direction of the move alone is not the cause: cutting changes it little (mean cosine 98%), and scaling translation and rotation each by a factor of its own did not help (38% in the trial run). All six axes have to stay in proportion.

## The change

```python
want = action[:6] / capacity[:6]
action[:6] = want / max(1.0, abs(want).max())
```

The same two lines replace the training target of TeAR ([train_adapter.py](train_adapter.py)) and the inverse ([run_cell.py](run_cell.py)).

## Limits

- Simulation only, three tasks, policies that read states instead of camera images. The paper uses image policies and a real arm for part of its tests, so its success rates cannot be compared with these.
- On Can the released TeAR and the released inverse do worse than no correction here. Most of the gain comes from this task; on Square it is small.
- The trial run and the changes made to the plan after the start are in [PLAN.md](PLAN.md), with the time they were made.
- GitHub's machines differ: the same episode ended differently in 0.3% of 21,450 repeats.

## Run it

Python 3.10 on Linux, no GPU. The [workflows](.github/workflows) hold the full runs.

```
bash setup.sh can
python train_adapter.py --lab /tmp/tam --task can --labels keep6 --seed 42 --ckpt /tmp/can.pth --demos /tmp/can.hdf5 --out adapters/can-keep6-42
python run_cell.py --lab /tmp/tam --task can --ckpt /tmp/can.pth --seed 1 --episodes 3 --curves 8 9 --adapters tear_keep6-42=adapters/can-keep6-42 --out can.jsonl
python stats.py      # all tables and tests from results/
python figure.py
```

`results/` holds one line per episode and method.

## Credit and license

Method, protocol and training code: S. Sagar and R. Senanayake, [MIT license](LICENSE-TAM). Policies and demonstrations: [robomimic](https://robomimic.github.io) (MIT). The code here: [MIT license](LICENSE).
