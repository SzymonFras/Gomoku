import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path
import pandas as pd
from matplotlib.ticker import FuncFormatter


def parse_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})


def extract_model_num(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.search(r"(\d+)", Path(str(val)).stem)
    return float(m.group(1)) if m else np.nan


def plot_training_loss(
    df: pd.DataFrame,
    title: str = "Loss function",
    save_path: Path | None = None,
):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 4.8))

    x = df["global_step"]
    ax.plot(x, df["loss_start"], label="Loss (iteration start)", color="#7f8c8d", alpha=0.65, linewidth=1.2)
    ax.plot(x, df["loss_end"], label="Loss (iteration end)", color="#2980b9", linewidth=2.0)
    ax.fill_between(x, df["loss_end"], df["loss_start"], color="#3498db", alpha=0.12)

    promoted_steps = df.loc[df["passed"], "global_step"]
    for idx, step in enumerate(promoted_steps):
        ax.axvline(
            step, color="#27ae60", linestyle="--", alpha=0.35, linewidth=1.0,
            label="Evaluation Passed" if idx == 0 else None,
        )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Model iteration")
    ax.set_ylabel("Total Loss")
    ax.legend(loc="upper right")
    ax.set_xticks([1] + list(range(5, int(x.max()) + 1, 5)))
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_candidate_vs_master(
    df: pd.DataFrame,
    title: str = "Evaluation Candidate vs Master (95% CI Wilson)",
    z: float = 1.96,
    save_path: Path | None = None,
):
    valid = df[(df["eval_games_old"].fillna(0) > 0) & df["winrate_master"].notna()].copy()
    if valid.empty:
        return None

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(13, 5.0))

    y = valid["winrate_master"].values
    lo, hi = wilson_ci(y, valid["eval_games_old"].values, z=z)
    valid["err_lo"] = np.maximum(0.0, y - lo)
    valid["err_hi"] = np.maximum(0.0, hi - y)

    for passed_flag, color, label in [(True, "#27ae60", "Model Passed"), (False, "#c0392b", "Model Rejected")]:
        sub = valid[valid["passed"] == passed_flag]
        if not sub.empty:
            ax.errorbar(
                sub["global_step"], sub["winrate_master"],
                yerr=[sub["err_lo"], sub["err_hi"]],
                fmt="o", markersize=4.5, color=color, ecolor=color,
                elinewidth=0.9, capsize=2.5, alpha=0.82, label=label,
            )

    if "thr_old" in valid.columns and valid["thr_old"].notna().any():
        ax.step(
            valid["global_step"], valid["thr_old"], where="mid",
            color="#2c3e50", linestyle="--", linewidth=1.3, label="Threshold",
        )

    ax.axhline(50.0, color="#95a5a6", linestyle=":", linewidth=1.0)
    ax.set_ylim(0, 105)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Model iteration")
    ax.set_ylabel("Candidate winrate [%]")
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def wilson_ci(winrate_pct, n_games, z: float = 1.96):
    wr = np.asarray(winrate_pct, dtype=float)
    n = np.asarray(n_games, dtype=float)

    lo = np.full_like(wr, np.nan, dtype=float)
    hi = np.full_like(wr, np.nan, dtype=float)

    valid = np.isfinite(wr) & np.isfinite(n) & (n > 0)
    if not np.any(valid):
        return lo, hi

    p = np.clip(wr[valid] / 100.0, 0.0, 1.0)
    nv = n[valid]

    z2 = z ** 2
    denom = 1.0 + z2 / nv
    center = (p + z2 / (2.0 * nv)) / denom
    margin = (z * np.sqrt((p * (1.0 - p)) / nv + z2 / (4.0 * (nv ** 2)))) / denom

    lo[valid] = np.clip((center - margin) * 100.0, 0.0, 100.0)
    hi[valid] = np.clip((center + margin) * 100.0, 0.0, 100.0)
    return lo, hi


def plot_master_progression(
    df: pd.DataFrame,
    title: str = "Master versus Baseline Models (95% CI Wilson)",
    z: float = 1.96,
    save_path: Path | None = None,
):
    masters = df[df["passed"]].copy().reset_index(drop=True)
    if masters.empty:
        return None

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(13, 5.2))

    x_m = np.arange(1, len(masters) + 1)
    x_labels = [
        m.group() if (m := re.search(r"\d+", str(name))) else str(name)
        for name in masters["master_after"]
    ]

    series = [
        ("winrate_base", "eval_games_base", "model_21_rl", "first version of classic CNN", "#8e44ad", "s"),
        ("winrate_base", "eval_games_base", "model_40_rl", "20th version of classic CNN", "#8e44ad", "s"),
        ("winrate_base", "eval_games_base", "model_52_rl", "Last version of classic CNN", "#8e44ad", "s"),
        ("winrate_base", "eval_games_base", "model_1_rl", "ResNet (m1)", "#2980b9", "D"),
        ("winrate_heur", "eval_games_heur", None, "Heuristic Model", "#e67e22", "^"),
        ("winrate_base_resnet", "eval_games_base_resnet", None, "First ResNet model", "#16a085", "o"),
    ]

    for wr_col, games_col, b_filter, label, color, marker in series:
        if wr_col not in masters.columns or games_col not in masters.columns:
            continue

        mask = (masters[games_col].fillna(0) > 0) & masters[wr_col].notna()
        if b_filter is not None:
            mask &= masters["eval_baseline_model"].astype(str).str.contains(b_filter, na=False)

        sub = masters[mask]
        if sub.empty:
            continue

        y = sub[wr_col].values
        lo, hi = wilson_ci(y, sub[games_col].values, z=z)
        ax.errorbar(
            x_m[mask.values], y,
            yerr=[np.maximum(0.0, y - lo), np.maximum(0.0, hi - y)],
            fmt=f"-{marker}", color=color, ecolor=color,
            elinewidth=1.2, capsize=3.0, linewidth=1.8, markersize=5.5,
            label=label,
        )

    ax.axhline(50.0, color="#95a5a6", linestyle=":", linewidth=1.0)
    step_tick = max(1, len(x_m) // 25)
    ax.set_xticks(x_m[::step_tick])
    ax.set_xticklabels(x_labels[::step_tick], rotation=0, ha="center", fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Model version")
    ax.set_ylabel("Master winrate [%]")
    ax.legend(loc="lower right")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_buffer_samples(
    df: pd.DataFrame,
    title: str = "Replay Buffer Size",
    save_path: Path | None = None,
):
    valid = df[df["buffer_samples"].notna()].copy()
    if valid.empty:
        return None

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 4.8))

    x = valid["global_step"]
    y = pd.to_numeric(valid["buffer_samples"], errors="coerce")

    ax.plot(x, y, label="Buffer samples", color="#2980b9", linewidth=2.0, marker="o", markersize=4.0)
    ax.fill_between(x, 0, y, color="#3498db", alpha=0.12)

    promoted_steps = valid.loc[valid["passed"], "global_step"]
    for idx, step in enumerate(promoted_steps):
        ax.axvline(
            step, color="#27ae60", linestyle="--", alpha=0.35, linewidth=1.0,
            label="Evaluation Passed" if idx == 0 else None,
        )

    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(val):,}"))
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Model iteration")
    ax.set_ylabel("Samples in buffer")
    ax.legend(loc="lower right")
    ax.set_xticks([1] + list(range(5, int(x.max()) + 1, 5)))
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def load_training_logs(logs_dir=Path("logs")) -> pd.DataFrame:
    csv_files = sorted(logs_dir.glob("*.csv"))
    df = pd.concat([pd.read_csv(f).assign(_source_file=f.name) for f in csv_files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df[df["timestamp"] >= "2026-11-11"]
    df = df.sort_values(["timestamp", "_source_file", "iteration"], na_position="last").reset_index(drop=True)
    df["global_step"] = [i + 1 for i in range(len(df))]
    df["passed"] = parse_bool(df["passed"])
    df["model_num_before"] = df["master_before"].apply(extract_model_num)
    df["model_num_after"] = df["master_after"].apply(extract_model_num)
    return df


def save_all_training_plots(plots_dir="logs/plots") -> None:
    df = load_training_logs()
    if df.empty:
        return

    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plots = [
        (plot_training_loss, out_dir / "training_loss.png"),
        (plot_candidate_vs_master, out_dir / "candidate_vs_master.png"),
        (plot_master_progression, out_dir / "master_progression.png"),
    ]

    for plot_fn, save_path in plots:
        result = plot_fn(df, save_path=save_path)
        if result is not None:
            fig, _ = result
            plt.close(fig)