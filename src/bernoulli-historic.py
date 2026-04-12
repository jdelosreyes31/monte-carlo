import numpy as np
import pandas as pd

def bernoulli_month_sim(df, n_sim=20000):
    """
    Monte Carlo simulation of a betting month using probabilities and synthetic payouts.
    """
    n_bets = len(df)
    results = np.zeros(n_sim)

    win_amt = df["win_amount_sim"].values
    loss_amt = df["loss_amount_sim"].values
    prob = df["prob"].values

    for i in range(n_sim):
        outcomes = np.random.rand(n_bets) < prob
        results[i] = np.where(outcomes, win_amt, loss_amt).sum()

    return results

# --- Load and prepare data ---
df = pd.read_csv("Boom Shaka Laka - October.csv")

# --- Filter out unwanted bet type ---
df = df[df["Bet Type"] != "3 Man Non Insured"]

# --- Convert probability percentage to decimal ---
df["prob"] = df["Oddsjam % Chance to Hit"].str.rstrip("%").astype(float) / 100
df["prob"] = df["prob"].fillna(0)

# --- Parse Bet and Settled columns ---
df["Bet"] = df["Bet"].astype(float)
df["Settled"] = (
    df["Settled"]
    .replace("[\$,]", "", regex=True)
    .astype(float)
    .fillna(0)
)

# --- Compute actual profit from Settled ---
actual_profit = df["Settled"].sum() - df["Bet"].sum()
print(f"Actual profit this month: ${actual_profit:.2f}")

# --- Define payout multiplier (example: 25x) ---
# Replace 25 with the actual multiplier for each bet if you have a column
df["payout_multiplier"] = 25

# --- Compute synthetic win/loss amounts ---
df["win_amount_sim"] = df["Bet"] * (df["payout_multiplier"] - 1)  # net profit
df["loss_amount_sim"] = -df["Bet"]  # lose stake if fail

# --- Expected value diagnostics ---
df["exp_profit"] = df["prob"] * df["win_amount_sim"] + (1 - df["prob"]) * df["loss_amount_sim"]
total_expected_ev = df["exp_profit"].sum()
mean_ev_per_bet = df["exp_profit"].mean()

print(f"Total expected EV (simulation): ${total_expected_ev:.2f}")
print(f"Mean EV per bet: ${mean_ev_per_bet:.2f}")

# --- Run Bernoulli simulation ---
sims = bernoulli_month_sim(df, n_sim=100000)

# --- Output simulation results ---
median_sim = np.median(sims)
pct_5 = np.percentile(sims, 5)
pct_95 = np.percentile(sims, 95)

print("\n=== Bernoulli Simulation Results ===")
print(f"Median simulated profit: ${median_sim:.2f}")
print(f"5th–95th percentile: ${pct_5:.2f} → ${pct_95:.2f}")

# --- Compare actual profit to simulation ---
if actual_profit > pct_95:
    print("→ You likely ran hot (luck-aided).")
elif actual_profit < pct_5:
    print("→ You likely ran cold (unlucky month).")
else:
    print("→ Results are within normal variance.")
