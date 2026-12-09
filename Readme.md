# Gomoku AI — AlphaZero Engine

An artificial intelligence engine for Gomoku (**15×15** board) inspired by the **AlphaZero** architecture. The model learns to play from scratch using *Self-Play Reinforcement Learning* — without any database of human games — combining a deep neural network (ResNet / CNN) with Monte Carlo Tree Search (MCTS).

---

## Key Features

- **Two Network Architectures:** Lightweight **Classic CNN** (`AlphaZeroGomokuNet`) and deeper **ResNet** (`AlphaZeroResNet`) with dual Policy and Value heads.
- **MCTS with PUCT:** Guided tree search with opening temperature, Dirichlet noise during self-play, and deterministic play during evaluation.
- **8× Symmetry Augmentation:** Full $D_4$ dihedral board augmentations (rotations and reflections) applied to training samples.
- **Dynamic Replay Buffer:** Sliding-window buffer aggregating recent self-play games, automatically expanding when candidates fail promotion.
- **Automated Arena & Logging:** Head-to-head candidate vs. master evaluation, baseline regression checks, and CSV telemetry.
- **Standalone Benchmark Suite:** Deterministic head-to-head matches (`play_match.py`) with paired openings and color swapping.
- **Playable GUI:** Interactive desktop interface to play directly against any trained checkpoint.

---

## Experimental Results

Full training curves, hyperparameter comparisons, and benchmark breakdowns are available in [`Gomoku_Results_Analysis.ipynb`](Gomoku_Results_Analysis.ipynb).

<table>
  <tr>
    <td align="center">
      <img src="plots/resnet_vs_baseline_models.png" alt="Training progress vs baseline models" width="420"><br>
      <sub><b>Training Progress vs. Baseline Models</b></sub>
    </td>
    <td align="center">
      <img src="plots/previous_models.png" alt="Model 19 vs previous checkpoints" width="420"><br>
      <sub><b>ResNet (m19) vs. Earlier Checkpoints</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="plots/mcts_impact.png" alt="MCTS Scaling" width="420"><br>
      <sub><b>MCTS Simulation Scaling (vs. Raw Network)</b></sub>
    </td>
    <td align="center">
      <img src="plots/c_puct.png" alt="Testing optimal PUCT" width="420"><br>
      <sub><b>Optimal c_puct Tuning (vs. Baseline 3.0)</b></sub>
    </td>
  </tr>
</table>

---

## Architecture & Training Loop

```text
Self-Play (MCTS + Dirichlet Noise)
        │
        ▼
Replay Buffer + 8× D4 Augmentation
        │
        ▼
Neural Network Training (Policy CE + Value MSE)
        │
        ▼
Arena Evaluation (Candidate vs Master & Baselines)
        │
        ▼
Promote New Master  /  Reject & Expand Buffer
```

- **Neural Network:** Takes the encoded 15×15 board state as input and outputs two heads in a single forward pass:
  - **Policy Head:** a probability distribution indicating the most promising moves to explore.
  - **Value Head:** an evaluation of the current board position in the range $[-1, 1]$.
- **Supported Architectures (`classic` vs. `resnet`):**
  - **`classic` (`AlphaZeroGomokuNet`):** A lightweight, standard CNN. Fast to run (~3× faster per simulation) and useful for quick experiments, baseline comparisons, or CPU inference, though limited in capturing complex tactics.
  - **`resnet` (`AlphaZeroResNet`):** A deeper Residual Network with skip connections that prevent vanishing gradients and enable learning complex spatial patterns and long-range tactical threats.
- **MCTS + PUCT:** Selectively expands the game tree, balancing exploitation ($Q$) and exploration ($P$) via:

$$U(s, a) = Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)}$$

- **Training Loop (Self-Play):**
  1. **Self-Play:** The current best model plays games against itself guided by MCTS.
  2. **Data Augmentation:** Exploits board symmetries (8× more training data via rotations and reflections).
  3. **Training:** Minimizes a combined loss function (*Cross-Entropy* for Policy + *MSE* for Value).
  4. **Arena (Evaluation):** A newly trained model (Candidate) plays a match series against the current champion (Master) and replaces it upon exceeding the win-rate threshold.

---

## Prerequisites

- Python 3.14.6
- NVIDIA GPU with **CUDA** support *(optional — the engine also runs on CPU, but it will be significantly slower)*

---

## Configuration & Usage

All training hyperparameters, MCTS settings (number of simulations, $c_{\text{puct}}$, temperature), and model paths are controlled centrally in `config.yaml`. Review and adjust these parameters before running training or evaluation.

### Running the Project (`main.py`)

```bash
# Play against the AI (GUI)
python main.py --mode gui

# Run the Self-Play RL training loop
python main.py --mode train

# Optional: override number of iterations from config.yaml
python main.py --mode train --iterations 10
```

### Initializing a New Model (`init_new_model.py`)

If you want to start training a new model from scratch, run `init_new_model.py` first to prepare the initial checkpoint (or warmup dataset). Uncomment the desired function at the bottom of the script:

- **`init_fresh_alphazero_model()`** — initializes a new model with random weights (`classic` or `resnet` architecture) for a pure cold start.
- **`generate_warmup_data()`** — generates an initial dataset of games played by the heuristic bot (see `select_weighted_move` in `players_logic.py`), augmented with 8× board symmetries.
- **`bootstrap_resnet_from_buffer()`** — pre-trains a fresh `resnet` model on the replay buffer for a faster warm start *(requires existing warmup data in `Data_rfl/`)*.

### Running Benchmarks & Tests

```bash
# Run configured head-to-head benchmarks
python play_match.py
