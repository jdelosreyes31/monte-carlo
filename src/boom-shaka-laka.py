import numpy as np
import math
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

# --- Simulation Parameters ---
bankroll = 4000
num_trials = 100_000
payout = 25  # 25x payout
half_kelly = False  # toggle for actual betting strategy

# EV RANGE FORMAT:
# [num_bets, EV_min, EV_max, optional_manual_amount]
bets = [
    [75, 0.06, 0.06, 11],
    [45, 0.17, 0.17, 25],
]
# bets = [
#     [70, 0.14, 0.14, 25],
#     [30, 0.22, 0.22, 25],
# ]


# --- Kelly Formula ---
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

print("\n=== Kelly Bet Size Recommendations ===\n")

for b in bets:
    n_bets, ev_min, ev_max = b[0], b[1], b[2]
    manual_amount = b[3] if len(b) > 3 else None

    # Draw a random EV in the range (uniform)
    ev = np.random.uniform(ev_min, ev_max)

    # Kelly bet sizes (full + half)
    full_kelly_fraction = kelly_fraction(payout, ev, half=False)
    half_kelly_fraction = kelly_fraction(payout, ev, half=True)

    full_kelly_bet = math.ceil(bankroll * full_kelly_fraction)
    half_kelly_bet = math.ceil(bankroll * half_kelly_fraction)

    # Determine actual bet size (manual overrides)
    if manual_amount is not None:
        bet_amount = manual_amount
        source = "Manual amount"
    else:
        bet_amount = full_kelly_bet if not half_kelly else half_kelly_bet
        source = "Kelly-derived"

    p_win = 1 / (payout / (1 + ev))
    ev_profit_per_bet = bet_amount * ev
    total_expected_profit += ev_profit_per_bet * n_bets
    total_stake_planned += bet_amount * n_bets

    label = f"{int(ev_min*100)}–{int(ev_max*100)}% EV"
    ev_by_range[label] = ev_by_range.get(label, 0) + (ev_profit_per_bet * n_bets)

    # STORE
    bet_data.append({
        "num_bets": n_bets,
        "ev": ev,
        "bet_amount": bet_amount,
        "p_win": p_win,
        "label": label
    })

    # --- PRINT BET SIZING SUMMARY ---
    print(f"EV Range: {label}")
    print(f"  EV used for this simulation batch: {ev*100:.2f}%")
    print(f"  Full Kelly bet: ${full_kelly_bet:,}")
    print(f"  Half Kelly bet: ${half_kelly_bet:,}")
    print(f"  Actual bet used: ${bet_amount:,} ({source})\n")

print("\n=== Beginning Monte Carlo Simulation... ===\n")

# --- Monte Carlo Simulation ---
final_bankrolls = np.zeros(num_trials)
for i in range(num_trials):
    br = bankroll
    for bet in bet_data:
        n = bet["num_bets"]
        ev = bet["ev"]
        bet_amt = bet["bet_amount"]
        p_win = bet["p_win"]

        outcomes = np.random.rand(n) < p_win
        profit = np.sum(outcomes) * bet_amt * (payout - 1) - np.sum(~outcomes) * bet_amt
        br += profit

    final_bankrolls[i] = br

# --- Analysis ---
mean_final = np.mean(final_bankrolls)
std_final = np.std(final_bankrolls)
p25 = np.percentile(final_bankrolls, 25)
p50 = np.percentile(final_bankrolls, 50)
p75 = np.percentile(final_bankrolls, 75)
p99 = np.percentile(final_bankrolls, 99)
ci_lo, ci_hi = np.percentile(final_bankrolls, [2.5, 97.5])
expected_final = bankroll + total_expected_profit
difference = p50 - expected_final
pct_diff_from_ev = (difference / expected_final * 100) if expected_final != 0 else 0

risk_1500 = np.mean(final_bankrolls < 1500) * 100
risk_2000 = np.mean(final_bankrolls < 2000) * 100
risk_2400 = np.mean(final_bankrolls < 2400) * 100
prob_loss = np.mean(final_bankrolls < bankroll) * 100
cvar_5 = np.mean(final_bankrolls[final_bankrolls <= np.percentile(final_bankrolls, 5)])

skewness = skew(final_bankrolls)
kurt_val = kurtosis(final_bankrolls)

returns = (final_bankrolls - bankroll) / bankroll
sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else np.nan
downside_returns = returns[returns < 0]
sortino = np.mean(returns) / np.std(downside_returns) if np.std(downside_returns) > 0 else np.nan

# --- Print Diagnostics ---
print("=== Monte Carlo Simulation Diagnostics ===\n")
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
print(f"Kurtosis: {kurt_val:.3f}")

if difference > 0:
    print("→ Median is above expected EV → model performing well.")
else:
    print("→ Median is below expected EV → outcomes are luck-aided or volatile.")

# --- EV Range Bar Chart ---
sns.set(style="whitegrid")

if ev_by_range:
    labels, values = zip(*ev_by_range.items())
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x=list(labels), y=list(values))
    ax.set_title("Total Expected Profit by EV Range")
    ax.set_xlabel("EV Range")
    ax.set_ylabel("Total Expected Profit ($)")
    for i, v in enumerate(values):
        ax.text(i, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.show()

# --- Percentile Outcomes Distribution Chart ---
plt.figure(figsize=(12, 6))
ax = plt.gca()

# Create histogram/density plot
n, bins, patches = plt.hist(final_bankrolls, bins=50, density=True, alpha=0.6, 
                            color='steelblue', edgecolor='black', linewidth=0.5)

# Add percentile markers (gears)
percentiles = [p25, p50, p75, p99]
percentile_labels = ['25th', '50th', '75th', '99th']
colors = ['orange', 'green', 'blue', 'red']

for p_val, label, color in zip(percentiles, percentile_labels, colors):
    # Find the y-position for the marker (on the histogram)
    bin_idx = np.digitize(p_val, bins) - 1
    bin_idx = min(bin_idx, len(n) - 1)
    y_pos = n[bin_idx] if bin_idx >= 0 else n[0]
    
    # Draw vertical line
    plt.axvline(x=p_val, color=color, linestyle='--', linewidth=2, alpha=0.7, 
                label=f'{label} percentile: ${p_val:,.0f}')
    
    # Add marker/gear symbol
    plt.plot(p_val, y_pos, marker='o', markersize=10, color=color, 
             markeredgecolor='black', markeredgewidth=1.5, zorder=5)

# Add mean line
plt.axvline(x=mean_final, color='purple', linestyle='-', linewidth=2.5, 
            label=f'Mean: ${mean_final:,.0f}', zorder=4)

plt.xlabel('Final Bankroll ($)', fontsize=12)
plt.ylabel('Density', fontsize=12)
plt.title('Distribution of Final Bankroll Outcomes with Percentile Markers', fontsize=14, fontweight='bold')
plt.legend(loc='best', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
