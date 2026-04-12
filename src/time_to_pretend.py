import numpy as np
import math
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import skew, kurtosis

# --- Simulation Parameters ---
bankroll = 2400
num_trials = 100_000       # number of months per experiment
n_experiments = 1000        # number of separate experiments
payout = 25
half_kelly = False

# Each row: [number_of_bets, EV%, optional_bet_amount]
bets = [
    [15, 0.04, 5],
    [45, 0.08, 9],
    [55, 0.12, 13],
    [35, 0.16, 17],
    [25, 0.20, 21],
]


# --- Helper: Kelly Formula ---
def kelly_fraction(payout, ev, half=False):
    p = 1 / (payout / (1 + ev))
    q = 1 - p
    b = payout - 1
    k = (b * p - q) / b
    if half:
        k /= 2
    return max(k, 0)

# --- Precompute bet data ---
bet_data = []
total_expected_profit = 0
ev_by_range = {}
total_stake_planned = 0

for b in bets:
    n_bets, ev = b[0], b[1]
    manual_amount = b[2] if len(b) > 2 else None

    if manual_amount is not None:
        bet_amount = manual_amount
    else:
        frac = kelly_fraction(payout, ev, half=half_kelly)
        bet_amount = math.ceil(bankroll * frac)

    p_win = 1 / (payout / (1 + ev))

    ev_profit_per_bet = bet_amount * ev
    total_expected_profit += ev_profit_per_bet * n_bets
    total_stake_planned += bet_amount * n_bets

    ev_by_range[f"{int(ev*100)}% EV"] = ev_by_range.get(f"{int(ev*100)}% EV", 0) + (ev_profit_per_bet * n_bets)

    bet_data.append({
        "num_bets": n_bets,
        "ev": ev,
        "bet_amount": bet_amount,
        "p_win": p_win,
    })

expected_final = bankroll + total_expected_profit

# --- One Experiment Function ---
def run_experiment(num_trials, bet_data, bankroll, payout, expected_final):
    final_bankrolls = np.zeros(num_trials)
    rng = np.random.default_rng()

    for i in range(num_trials):
        br = bankroll
        for bet in bet_data:
            n, ev, bet_amt, p_win = bet["num_bets"], bet["ev"], bet["bet_amount"], bet["p_win"]
            outcomes = rng.random(n) < p_win
            profit = np.sum(outcomes) * bet_amt * (payout - 1) - np.sum(~outcomes) * bet_amt
            br += profit
        final_bankrolls[i] = br

    mean_final = np.mean(final_bankrolls)
    p50 = np.percentile(final_bankrolls, 50)
    p75 = np.percentile(final_bankrolls, 75)
    p99 = np.percentile(final_bankrolls, 99)
    ci_lo, ci_hi = np.percentile(final_bankrolls, [2.5, 97.5])
    risk_1500 = np.mean(final_bankrolls < 1500) * 100
    risk_2000 = np.mean(final_bankrolls < 2000) * 100
    risk_2400 = np.mean(final_bankrolls < 2400) * 100
    prob_loss = np.mean(final_bankrolls < bankroll) * 100
    cvar_5 = np.mean(final_bankrolls[final_bankrolls <= np.percentile(final_bankrolls, 5)])
    skewness = skew(final_bankrolls)
    kurt = kurtosis(final_bankrolls)

    returns = (final_bankrolls - bankroll) / bankroll
    sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else np.nan
    downside_returns = returns[returns < 0]
    sortino = np.mean(returns) / np.std(downside_returns) if np.std(downside_returns) > 0 else np.nan
    difference = p50 - expected_final
    pct_diff_from_ev = (difference / expected_final * 100) if expected_final != 0 else 0.0

    return {
        "mean": mean_final,
        "median": p50,
        "p75": p75,
        "p99": p99,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "risk_1500": risk_1500,
        "risk_2000": risk_2000,
        "risk_2400": risk_2400,
        "prob_loss": prob_loss,
        "cvar_5": cvar_5,
        "sharpe": sharpe,
        "sortino": sortino,
        "skew": skewness,
        "kurt": kurt,
        "diff_from_ev": difference,
        "pct_diff_from_ev": pct_diff_from_ev
    }

# --- Run Multiple Experiments ---
all_metrics = []
for exp in range(n_experiments):
    m = run_experiment(num_trials, bet_data, bankroll, payout, expected_final)
    all_metrics.append(m)
    if (exp+1) % 10 == 0:
        print(f"Completed {exp+1}/{n_experiments} experiments...")

metrics_df = pd.DataFrame(all_metrics)

# --- Summary Across Experiments ---
summary = metrics_df.agg(['mean', 'std', 'min', 'max']).T
print("\n=== Aggregate Results Across Experiments ===\n")
print(summary[['mean', 'std', 'min', 'max']])

print("\n→ Mean and Std show how stable each metric is across experiments.")
print("→ If std is small relative to mean, your system is statistically stable.\n")

# --- Key Insights ---
print("Highest Probability of Monthly Loss:", metrics_df['prob_loss'].max())
print("Highest Chance of dropping below $2400:", metrics_df['risk_2400'].max())
print("Lowest Median bankroll observed:", metrics_df['median'].min())
print("Highest Median bankroll observed:", metrics_df['median'].max())

# --- Plot Stability of Selected Metrics ---
sns.set(style="whitegrid")
plt.figure(figsize=(10, 6))
sns.histplot(metrics_df['risk_2400'], bins=25, color="#C44E52", alpha=0.8)
plt.title("Distribution of P(final < $2400) Across Experiments")
plt.xlabel("Chance of Ending Below $2400 (%)")
plt.ylabel("Experiment Count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.histplot(metrics_df['median'], bins=25, color="#4C72B0", alpha=0.8)
plt.title("Distribution of Median Bankroll Across Experiments")
plt.xlabel("Median Final Bankroll ($)")
plt.ylabel("Experiment Count")
plt.tight_layout()
plt.show()

print("\n=== EV Totals per Range ===")
for k, v in ev_by_range.items():
    print(f"  {k}: ${v:.2f}")
print(f"\nExpected total profit from EV: ${total_expected_profit:.2f}")
print(f"Total stake planned: ${total_stake_planned:.2f}")