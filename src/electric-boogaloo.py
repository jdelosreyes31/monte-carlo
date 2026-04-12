import numpy as np
import math
from scipy.stats import skew, kurtosis
from scipy.optimize import fsolve, root_scalar
import seaborn as sns
import matplotlib.pyplot as plt

# --- CONFIG ---
bankroll = 2400
num_trials = 100_000
half_kelly = False  # whether to use half-Kelly approx

# Parlay payouts (gross multipliers)
PAYOUT_6 = 25.0   # 6/6
PAYOUT_5 = 10.0   # 5/6
PAYOUT_4 = 0.25   # 4/6

# --- BET SPEC ---
# Each row: [number_of_parlays, EV%, optional_bet_amount, optional_p6]
# optional_p6 = explicit probability of hitting all 6 legs (e.g., 0.025 for 2.5%)
bets = [
    [10, 0.04, 5, 0.025],   # EV=4%
    [25, 0.08, 9, 0.026],   # EV=8%
    [45, 0.12, 13, 0.027],  # EV=12%
    [40, 0.16, 17, 0.028],  # EV=16%
    [30, 0.20, 21, 0.029],  # EV=20%
]

# --- HELPERS ---
def parlay_ev_from_p(p_leg):
    """Return EV (net fraction) for a 6-leg parlay with per-leg p, including 4/5/6 payouts."""
    p6 = p_leg ** 6
    p5 = 6 * (p_leg ** 5) * (1 - p_leg)
    p4 = 15 * (p_leg ** 4) * ((1 - p_leg) ** 2)
    M = PAYOUT_6 * p6 + PAYOUT_5 * p5 + PAYOUT_4 * p4
    return M - 1.0, p6, p5, p4  # EV (net), and the three probabilities

def solve_p_leg_from_target_ev(ev_target):
    """
    Solve for per-leg probability that produces the given net EV for a 6-leg parlay.
    ev_target is net fraction of bet (e.g., 0.04 for 4%).
    """
    def ev_equation(p):
        p6 = p**6
        p5 = 6 * (p**5) * (1-p)
        p4 = 15 * (p**4) * ((1-p)**2)
        M = PAYOUT_6 * p6 + PAYOUT_5 * p5 + PAYOUT_4 * p4
        net_ev = M - 1.0
        return net_ev - ev_target

    # Use realistic lower and upper bounds for small EV
    p_min, p_max = 0.40, 0.55

    if ev_equation(p_min) * ev_equation(p_max) > 0:
        raise ValueError(
            f"Target EV={ev_target:.3f} outside achievable range "
            f"[{ev_equation(p_min)+ev_target:.3f}, {ev_equation(p_max)+ev_target:.3f}]"
        )

    sol = root_scalar(ev_equation, bracket=[p_min, p_max])
    if not sol.converged:
        raise ValueError(f"Could not solve p_leg for EV={ev_target}")
    return sol.root



def effective_kelly_fraction_from_multitier(p6, p5, p4, half=False):
    """
    Approximate Kelly for multi-tier payout by mapping to an effective binary outcome:
      - p_win = P(any payout) = p6 + p5 + p4
      - average multiplier on those wins M_win = (25*p6 + 10*p5 + 0.25*p4) / p_win
      - effective b = M_win - 1
    Then binary Kelly: f = (b*p_win - (1-p_win)) / b
    """
    p_win = p6 + p5 + p4
    if p_win <= 0:
        return 0.0
    M_win = (PAYOUT_6 * p6 + PAYOUT_5 * p5 + PAYOUT_4 * p4) / p_win
    b = M_win - 1.0
    if b <= 0:
        return 0.0
    f = (b * p_win - (1 - p_win)) / b
    if half:
        f /= 2.0
    return max(f, 0.0)

# --- Build bet data ---
bet_data = []
total_expected_profit = 0.0
ev_by_range = {}
total_stake_planned = 0.0

for row in bets:
    n_bets = int(row[0])
    ev_given = float(row[1])         # provided EV% (for reporting / comparison)
    manual_amount = row[2] if len(row) > 2 else None
    provided_p6 = row[3] if len(row) > 3 else None

    # Derive per-leg probability
    if provided_p6 is not None:
        p6 = float(provided_p6)
        p_leg = p6 ** (1.0 / 6.0)
    else:
        p_leg = solve_p_leg_from_target_ev(ev_given)
        p6 = p_leg ** 6

    # compute exact P5 and P4 from p_leg
    p5 = 6 * (p_leg ** 5) * (1 - p_leg)
    p4 = 15 * (p_leg ** 4) * ((1 - p_leg) ** 2)
    ev_check, _, _, _ = parlay_ev_from_p(p_leg)

    # choose stake
    if manual_amount is not None:
        bet_amount = float(manual_amount)
    else:
        k_frac = effective_kelly_fraction_from_multitier(p6, p5, p4, half=half_kelly)
        bet_amount = math.ceil(bankroll * k_frac)

    # EV contribution per parlay type
    ev_profit_per_bet = ev_given * bet_amount
    total_expected_profit += ev_profit_per_bet * n_bets
    total_stake_planned += bet_amount * n_bets
    ev_by_range[f"{int(ev_given*100)}% EV"] = ev_by_range.get(f"{int(ev_given*100)}% EV", 0.0) + (ev_profit_per_bet * n_bets)

    bet_data.append({
        "num_bets": n_bets,
        "ev_given": ev_given,
        "bet_amount": bet_amount,
        "p_leg": p_leg,
        "p6": p6,
        "p5": p5,
        "p4": p4,
        "ev_check": ev_check,
        "k_frac_approx": effective_kelly_fraction_from_multitier(p6, p5, p4, half=half_kelly),
    })

# --- Sanity table ---
print("Per-parlay diagnostics (derived from EV):")
print(" n | EV% | bet_amt |   p_leg  |   P6(6/6)  |   P5(5/6)  |   P4(4/6)  | EV_check")
for d in bet_data:
    print(f"{int(d['num_bets']):2d} | {d['ev_given']*100:4.0f}% | ${int(d['bet_amount']):5d}   | "
          f"{d['p_leg']:.5f} | {d['p6']:.6f} | {d['p5']:.6f} | {d['p4']:.6f} | {d['ev_check']:.5f}")

print(f"\nTotal expected profit from EV across all bets: ${total_expected_profit:.2f}")
print(f"Total planned stake across all parlays: ${total_stake_planned:.2f}\n")

# --- Monte Carlo Simulation ---
final_bankrolls = np.zeros(num_trials)
rng = np.random.default_rng(42)

for i in range(num_trials):
    br = bankroll
    for d in bet_data:
        n = d["num_bets"]
        stake = d["bet_amount"]
        p_leg = d["p_leg"]
        successes = rng.binomial(6, p_leg, size=n)
        profit = np.zeros_like(successes, dtype=float)

        mask6 = (successes == 6)
        profit[mask6] = stake * (PAYOUT_6 - 1)

        mask5 = (successes == 5)
        profit[mask5] = stake * (PAYOUT_5 - 1)

        mask4 = (successes == 4)
        profit[mask4] = stake * (PAYOUT_4 - 1)

        mask_other = ~(mask6 | mask5 | mask4)
        profit[mask_other] = -stake

        br += profit.sum()
    final_bankrolls[i] = br

# --- Diagnostics & metrics ---
mean_final = np.mean(final_bankrolls)
p50 = np.percentile(final_bankrolls, 50)
p75 = np.percentile(final_bankrolls, 75)
p99 = np.percentile(final_bankrolls, 99)
ci_lo, ci_hi = np.percentile(final_bankrolls, [2.5, 97.5])
expected_final = bankroll + total_expected_profit
difference = p50 - expected_final
pct_diff_from_ev = (difference / expected_final * 100) if expected_final != 0 else 0.0

risk_1500 = np.mean(final_bankrolls < 1500) * 100
risk_2000 = np.mean(final_bankrolls < 2000) * 100
risk_2400 = np.mean(final_bankrolls < 2400) * 100
prob_loss = np.mean(final_bankrolls < bankroll) * 100
cvar_5 = np.mean(final_bankrolls[final_bankrolls <= np.percentile(final_bankrolls, 5)])

returns = (final_bankrolls - bankroll) / bankroll
sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else np.nan
downside_returns = returns[returns < 0]
sortino = np.mean(returns) / np.std(downside_returns) if np.std(downside_returns) > 0 else np.nan
skewness = skew(final_bankrolls)
kurt = kurtosis(final_bankrolls)

# --- Output ---
print("\n=== Monte Carlo Simulation Diagnostics (EV-derived per-leg probability) ===\n")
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
