import numpy as np
import math
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

# --- Simulation Parameters ---
bankroll = 24270
num_trials = 100_000
payout = 25  # 25x payout
half_kelly = False  # toggle between full or half Kelly

# Each row: [number_of_bets, EV%, optional_bet_amount]
bets = [
    [15, 0.04, 5],
    [45, 0.08, 9],
    [55, 0.12, 13],
    [35, 0.16, 17],
    [25, 0.20, 21],
]

# --- Helper function for Kelly ---
def kelly_fraction(payout, ev, half=False):
    """Calculate optimal Kelly fraction (can be half Kelly)."""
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

print("=== Bet Details and Suggested Kelly Amounts ===")
for b in bets:
    n_bets, ev = b[0], b[1]
    manual_amount = b[2] if len(b) > 2 else None

    # Compute Kelly fraction & suggested bet
    suggested_frac = kelly_fraction(payout, ev, half=half_kelly)
    suggested_bet = math.ceil(bankroll * suggested_frac)

    # Determine actual bet amount
    if manual_amount is not None:
        bet_amount = manual_amount
    else:
        bet_amount = suggested_bet

    # Calculate implied win probability
    p_win = 1 / (payout / (1 + ev))

    # Expected profit for this bet type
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

    print(f"EV {int(ev*100)}%: num_bets={n_bets}, manual_bet={manual_amount}, suggested_kelly_bet={suggested_bet}")

# --- Monte Carlo Simulation ---
final_bankrolls = np.zeros(num_trials)

for i in range(num_trials):
    br = bankroll
    for bet in bet_data:
        n, ev, bet_amt, p_win = bet["num_bets"], bet["ev"], bet["bet_amount"], bet["p_win"]
        outcomes = np.random.rand(n) < p_win
        profit = np.sum(outcomes) * bet_amt * (payout - 1) - np.sum(~outcomes) * bet_amt
        br += profit
    final_bankrolls[i] = br

# --- Analysis ---
mean_final = np.mean(final_bankrolls)
std_final = np.std(final_bankrolls)
p50 = np.percentile(final_bankrolls, 50)
p75 = np.percentile(final_bankrolls, 75)
p99 = np.percentile(final_bankrolls, 99)
ci_lo, ci_hi = np.percentile(final_bankrolls, [2.5, 97.5])
expected_final = bankroll + total_expected_profit
difference = p50 - expected_final
pct_diff_from_ev = (difference / expected_final * 100) if expected_final != 0 else 0.0

# Risk metrics
risk_1500 = np.mean(final_bankrolls < 1500) * 100
risk_2000 = np.mean(final_bankrolls < 2000) * 100
risk_2400 = np.mean(final_bankrolls < 2400) * 100
prob_loss = np.mean(final_bankrolls < bankroll) * 100
cvar_5 = np.mean(final_bankrolls[final_bankrolls <= np.percentile(final_bankrolls, 5)])

# Distribution shape
skewness = skew(final_bankrolls)
kurt = kurtosis(final_bankrolls)

# Performance metrics
returns = (final_bankrolls - bankroll) / bankroll
sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else np.nan
downside_returns = returns[returns < 0]
sortino = np.mean(returns) / np.std(downside_returns) if np.std(downside_returns) > 0 else np.nan

# --- Results ---
print("\n=== Monte Carlo Simulation Diagnostics ===\n")
print(f"Total expected profit from EV: ${total_expected_profit:.2f}")
print(f"Mean final bankroll: ${mean_final:.2f}")
print(f"50th percentile (median): ${p50:.2f}")
print(f"75th percentile: ${p75:.2f}")
print(f"99th percentile: ${p99:.2f}")
print(f"95% Confidence Interval: [${ci_lo:.0f}, ${ci_hi:.0f}]")
print(f"Chance of ending below $1500: {risk_1500:.2f}%")
print(f"Chance of ending below $2000: {risk_2000:.2f}%")
print(f"Chance of ending below $2400: {risk_2400:.2f}%")
print(f"Probability of total loss (< start): {prob_loss:.2f}%")
print(f"Expected shortfall (worst 5% avg): ${cvar_5:.2f}")
print(f"Median total stake placed: ${total_stake_planned:.2f}\n")

print("EV totals per range:")
for k, v in ev_by_range.items():
    print(f"  {k}: ${v:.2f}")
print()

print(f"Difference between median bankroll and EV expectation: ${difference:.2f}")
print(f"Percent difference from EV: {pct_diff_from_ev:.2f}%")
print(f"Sharpe Ratio: {sharpe:.3f}")
print(f"Sortino Ratio: {sortino:.3f}")
print(f"Skewness: {skewness:.3f}")
print(f"Kurtosis: {kurt:.3f}")

if difference > 0:
    print("→ Median is above expected EV → model performing well.")
else:
    print("→ Median is below expected EV → outcomes are luck-aided or volatile.")
