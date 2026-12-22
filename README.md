<p align="center"><img src="assets/banner.png" alt="FNO demo: train on 32 by 32, run on 128 by 128" width="100%"></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-b7f34a">
</p>

Train a small Fourier Neural Operator (FNO) on a blurry 32 × 32 version of a swirling flow. Then give it new flows at 128 × 128, a grid it has never seen. The error stays almost the same.

This is the demo from the video *Neural Operators (FNO) Explained*.

<p align="center"><img src="assets/result.png" alt="One unseen flow on both grids: the start, the solver's answer, the FNO's answer and the difference" width="100%"></p>

The flow in the picture is a typical one out of the 20 test flows, not the best one.

## The idea

The network learns one rule: *flow now → flow one second later*. Its learned numbers belong to waves, not to pixels. Wave number three is the same wave whether you draw it with 32 points or with 128, so the same trained network runs on both.

```mermaid
flowchart LR
    A["flow now"] --> L["lift: 1 number per point → 32"]
    L --> F["Fourier transform"]
    subgraph layer ["Fourier layer, repeated 4 times"]
        F --> K["keep the slow waves, multiply by learned numbers"]
        K --> I["back to a picture"]
        W["point-by-point path"] --> P(("+"))
        I --> P
    end
    L --> W
    P --> O["flow one second later"]
```

## Results

Average error on 20 flows the network never saw. "Error" is the size of the mistake divided by the size of the answer. Each run has new flows and new starting weights.

| Seed | 32 × 32 (trained on this) | 64 × 64 (never seen) | 128 × 128 (never seen) |
|---|---|---|---|
| 1 | 4.05% | 4.23% | 4.28% |
| 2 | 4.02% | 4.18% | 4.23% |
| 3 | 4.24% | 4.39% | 4.44% |

This is a small toy problem. It shows the idea and proves nothing about real weather.

## Try it

```bash
git clone https://github.com/maghasemi/fno-zero-shot-demo.git
cd fno-zero-shot-demo
pip install -r requirements.txt
python train_demo.py
python plot_demo.py
```

It runs on a normal laptop, without a graphics card, in about 6 minutes on our Mac. Most of that is the classic solver making the training flows. They are saved in `out/`, so the next run with the same seed is faster.

| File | What it does |
|---|---|
| `flow.py` | the classic solver that makes the training data, in plain numpy |
| `train_demo.py` | trains on 32 × 32, tests on 32, 64 and 128 |
| `fno.py` | the FNO written out by hand, to read every step |
| `plot_demo.py` | draws the picture above |

`train_demo.py` uses the official [neuraloperator](https://github.com/neuraloperator/neuraloperator) library. Add `--from-scratch` to train the hand-written version instead, or `--seed 2` for new flows.

One detail that is easy to miss: the library counts waves in both directions, so `n_modes=(12, 12)` keeps waves up to about number 6. The hand-written version has `waves=12` and really keeps the lowest 12.

The hand-written version is there to be read, not to win. On the same 200 flows its error is about 19% on 32 × 32 and 20% on 128 × 128. It has over three times as many learned numbers as the library model, and it memorises the training flows. But notice that the error still barely changes with the grid. That part comes from the design, not from the training.

## What this does not show

- **It cannot invent detail.** If the 32 × 32 data never captured an important piece of the physics, a finer grid will not bring it back. These flows are smooth, so 32 × 32 is enough for them.
- **It is not a speed test.** At this tiny size a good classic solver is about as fast.
- **It only knows flows like the ones it trained on.** We made the starting swirls 3 times stronger and ran the same trained network again, without retraining. The error jumped from about 4% to about 44%. At 6 times stronger it was about 72%. It never warns you.

## Further reading

- Li et al. (2021). [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895). The original paper; the flow here follows its Navier-Stokes example.
- Kovachki et al. (2023). [Neural Operator: Learning Maps Between Function Spaces](https://www.jmlr.org/papers/v24/21-1524.html).
- McGreivy & Hakim (2024). [Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations](https://arxiv.org/abs/2407.07218).

## License

[MIT](LICENSE)
