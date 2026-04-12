"""
biased_roulette_mc.py

Monte Carlo simulation of a double-zero roulette wheel with dealer bias and
a "remove cold numbers" betting strategy.

Now includes:
✅ Preset cold numbers option (manual override)
✅ Toggle to switch between automatic cold removal and manual list
✅ Clean summary output + plots

Author: ChatGPT (GPT-5)
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict

# -----------------------------
# Core wheel / bias functions
# -----------------------------
def make_biased_wheel(n_pockets=38,
                      hotspot_indices: List[int] = None,
                      hotspot_strength: float = 0.05,
                      contiguous_hotspot: bool = False,
                      contiguous_length: int = 3,
                      rng: np.random.Generator = None) -> np.ndarray:
    """
    Create a probability vector for an n_pockets roulette wheel.
    - hotspot_indices: list of pocket indices to boost.
    - hotspot_strength: absolute probability mass to add across hotspots total
      (distributed equally). Example: 0.05 adds +5% total probability distributed.
    - If hotspot_indices is None and contiguous_hotspot True, choose a random contiguous segment.
    Returns normalized probability array of length n_pockets.
    """
    if rng is None:
        rng = np.random.default_rng()

    base = np.ones(n_pockets, dtype=float)
    probs = base / base.sum()

    if hotspot_indices is None and contiguous_hotspot:
        start = rng.integers(0, n_pockets)
        hotspot_indices = [(start + i) % n_pockets for i in range(contiguous_length)]

    if hotspot_indices:
        add_each = hotspot_strength / len(hotspot_indices)
        for idx in hotspot_indices:
            probs[idx] += add_each
        probs = probs / probs.sum()

    return probs


# -----------------------------
# Simulation utilities
# -----------------------------
def spin_once(probs: np.ndarray, rng: np.random.Generator) -> int:
    return rng.choice(len(probs), p=probs)

def simulate_spins(probs: np.ndarray, n_spins: int, rng: np.random.Generator) -> np.ndarray:
    return np.bincount(rng.choice(len(probs), size=n_spins, p=probs), minlength=len(probs))


# -----------------------------
# Strategy: calibration + remove-cold
# -----------------------------
def calibrate_and_select_numbers(counts: np.ndarray,
                                 remove_frac: float = 0.20,
                                 max_bet_numbers: int = None,
                                 selection_mode: str = 'all_non_cold',
                                 preset_cold: List[int] = None) -> List[int]:
    """
    Decide which pockets to bet on after calibration.
    - remove_frac: fraction of pockets to mark as 'cold' (lowest frequency)
    - preset_cold: optional manual list of cold pockets to always exclude
    Returns list of pocket indices to bet on.
    """
    n = len(counts)
    sort_idx = np.argsort(counts)
    n_remove = int(np.floor(remove_frac * n))
    cold_idx = set(sort_idx[:n_remove])

    if preset_cold:
        cold_idx.update(preset_cold)  # Force these pockets to be excluded

    non_cold = [i for i in range(n) if i not in cold_idx]

    if max_bet_numbers is not None:
        non_cold_sorted = sorted(non_cold, key=lambda i: counts[i], reverse=True)
        return non_cold_sorted[:max_bet_numbers]

    return non_cold


# -----------------------------
# Betting / trial sim
# -----------------------------
def run_trial(probs: np.ndarray,
              n_spins: int,
              bankroll_start: float,
              bet_per_number: float,
              bet_numbers: List[int],
              rng: np.random.Generator) -> Dict[str, float]:
    """
    Run a single trial of n_spins:
    - bet_per_number: amount staked on each chosen pocket per spin (flat).
    - bet_numbers: list of pocket indices to bet each spin (same set every spin).
    """
    n_pockets_bet = len(bet_numbers)
    bankroll = bankroll_start
    net = 0.0

    for _ in range(n_spins):
        hit = spin_once(probs, rng)
        total_bet = bet_per_number * n_pockets_bet
        bankroll -= total_bet
        net -= total_bet

        if hit in bet_numbers:
            payout = 35 * bet_per_number
            bankroll += payout
            net += payout

    return {
        'final_bankroll': bankroll,
        'net': net
    }


# -----------------------------
# Monte Carlo runner
# -----------------------------
def monte_carlo(probs: np.ndarray,
                calibrate_spins: int = 2000,
                remove_frac: float = 0.20,
                max_bet_numbers: int = None,
                n_spins_per_trial: int = 500,
                bankroll_start: float = 1000.0,
                bet_per_number: float = 1.0,
                n_trials: int = 2000,
                rng_seed: int = None,
                preset_cold: List[int] = None) -> Dict:
    rng = np.random.default_rng(rng_seed)

    # Calibration
    if calibrate_spins > 0:
        cal_counts = simulate_spins(probs, calibrate_spins, rng)
    else:
        cal_counts = np.ones(len(probs))  # uniform dummy for manual mode

    chosen_numbers = calibrate_and_select_numbers(
        cal_counts,
        remove_frac=remove_frac,
        max_bet_numbers=max_bet_numbers,
        preset_cold=preset_cold
    )

    results = []
    for t in range(n_trials):
        trial_rng = np.random.default_rng(rng.integers(1_000_000_000))
        res = run_trial(probs, n_spins_per_trial, bankroll_start, bet_per_number, chosen_numbers, trial_rng)
        res['trial'] = t
        results.append(res)

    final_bankrolls = np.array([r['final_bankroll'] for r in results])
    nets = np.array([r['net'] for r in results])

    return {
        'chosen_numbers': chosen_numbers,
        'calibration_counts': cal_counts,
        'final_bankrolls': final_bankrolls,
        'nets': nets,
        'n_trials': n_trials,
        'n_spins_per_trial': n_spins_per_trial,
    }


# -----------------------------
# Summary and plotting
# -----------------------------
def summarize_and_plot(summary: Dict, bankroll_start: float):
    final = summary['final_bankrolls']
    net = summary['nets']

    mean_final = final.mean()
    median_final = np.median(final)
    std_final = final.std()
    p_above_start = np.mean(final > bankroll_start)
    p_ruin = np.mean(final <= 0)

    print(f"\n🎯 Strategy bet pockets ({len(summary['chosen_numbers'])}): {summary['chosen_numbers']}")
    print(f"Mean final bankroll: ${mean_final:.2f}")
    print(f"Median final bankroll: ${median_final:.2f}")
    print(f"Std deviation: ${std_final:.2f}")
    print(f"P(trial > start): {p_above_start:.1%}")
    print(f"P(ruin <= 0): {p_ruin:.1%}")

    plt.figure(figsize=(9, 5))
    plt.hist(net, bins=60, alpha=0.75)
    plt.axvline(np.mean(net), linestyle='--', label=f"mean net {np.mean(net):.2f}")
    plt.axvline(np.median(net), color='orange', linestyle='--', label=f"median net {np.median(net):.2f}")
    plt.title("Histogram of net profit per trial")
    plt.xlabel("Net profit ($)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.15)
    plt.show()


# -----------------------------
# Example execution
# -----------------------------
if __name__ == "__main__":
    N_POCKETS = 38

    # 🎯 Configurable controls
    USE_PRESET_COLD = True   # Toggle between manual or automatic cold system
    rng = np.random.default_rng(12345)

    # Define your betting system (hot numbers)
    hotspot_indices = [1, 27, 2, 8, 10, 11, 7, 4, 33, 14, 16, 32, 17, 26, 29]
    # Define manually preset cold numbers
    preset_cold_numbers = [31, 19, 12, 15, 34]
    # Map to indices (0–37)
    preset_cold_indices = [n for n in preset_cold_numbers]

    # Create biased wheel
    wheel_probs = make_biased_wheel(
        n_pockets=N_POCKETS,
        hotspot_indices=hotspot_indices,
        hotspot_strength=0.06,
        contiguous_hotspot=False,
        rng=rng
    )

    print("Sample wheel probabilities (first 10):", np.round(wheel_probs[:10], 4))

    # Monte Carlo parameters
    summary = monte_carlo(
        probs=wheel_probs,
        calibrate_spins=0 if USE_PRESET_COLD else 2000,
        remove_frac=0.0 if USE_PRESET_COLD else 0.25,
        max_bet_numbers=15,
        n_spins_per_trial=200,
        bankroll_start=500,
        bet_per_number=2.0,
        n_trials=1000,
        rng_seed=2025,
        preset_cold=preset_cold_indices if USE_PRESET_COLD else None
    )

    summarize_and_plot(summary, bankroll_start=500.0)
