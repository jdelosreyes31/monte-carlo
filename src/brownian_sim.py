# brownian_from_csv.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

sns.set(style="darkgrid")

# ------------- USER CONFIG -------------
FILE_PATH = "Boom Shaka Laka - October.csv"  # update if needed
START_BANKROLL = 1991.12
NUM_SIM = 5000                # number of Brownian sample paths
FUTURE_STEPS = 92          # how many future bets/time-steps to simulate
RNG_SEED = 42

# If your CSV doesn't have exact payouts for parlays, set reasonable defaults.
# Keys are number of legs_hit required (e.g., 6 => 25x), and fallback for exact equality.
# If you want to ignore multi-leg payouts and treat everything as single event use single-payout below.
PAYOUTS = {6: 25.0, 5: 10.0, 4: 0.25}  # multiplier (gross). e.g. 25x means stake*25 return.
DEFAULT_PAYOUT = 25.0  # fallback gross multiplier if no legs info exists
# ---------------------------------------

def load_and_inspect(path):
    df = pd.read_csv(path, sep=None, engine='python')  # auto-detect delimiter
    print("Columns detected:", list(df.columns))
    print("\nFirst 5 rows:")
    display = df.head().T
    print(display)
    return df

def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan

def compute_profit_row(row):
    """
    Returns profit in dollars for a single row using heuristics:
    1) If there's an explicit 'Profit' or 'Payout' or 'Return' column, use it.
       - Profit should be (payout - stake). If only Return/Payout present (gross), subtract stake.
    2) Else if 'Legs' and 'Legs Hit' present, use PAYOUTS mapping (gross multipliers) to compute payout.
    3) Else if EV Amount present AND Settled is missing, you can use EV Amount as expected profit (but prefer actual outcome).
    4) Otherwise return NaN.
    """
    # common column name possibilities
    col = row
    # 1) explicit profit / payout
    for profit_col in ["Profit", "profit", "Profit/Loss", "Payout", "Return", "Net Payout", "Winnings"]:
        if profit_col in row.index:
            val = row.get(profit_col)
            if pd.notna(val):
                try:
                    v = float(val)
                    # If this column is gross return (>= stake), try to detect and convert.
                    stake_candidate = safe_float(row.get("Bet", row.get("Stake", np.nan)))
                    if v >= 0 and stake_candidate and v > stake_candidate * 1.01:
                        # treat as gross return: profit = return - stake
                        return v - stake_candidate
                    return v
                except Exception:
                    pass

    # 2) legs-based logic
    if ("Legs" in row.index and "Legs Hit" in row.index) and pd.notna(row["Legs"]) and pd.notna(row["Legs Hit"]):
        try:
            legs = int(row["Legs"])
            legs_hit = int(row["Legs Hit"])
            stake = safe_float(row.get("Bet", row.get("Stake", np.nan)))
            if np.isnan(stake):
                # if stake missing, try EV Amount as proxy for stake*ev -> stake = ev_amount / ev%
                stake = np.nan
            # exact match: if legs_hit == legs and mapping exists
            if legs_hit == legs:
                gross_mult = PAYOUTS.get(legs, DEFAULT_PAYOUT)
                if not np.isnan(stake):
                    return stake * (gross_mult - 1.0)
            # partial hits: check if there is mapping for legs_hit (4/5 hits)
            if legs_hit in PAYOUTS:
                gross_mult = PAYOUTS[legs_hit]
                if not np.isnan(stake):
                    return stake * (gross_mult - 1.0)
            # if partial hit but no mapping, treat as loss or zero
            # sometimes 4/6 pays small rebate; if stake available try rebate assumption of 0
            if not np.isnan(stake):
                # decide: if legs_hit >= max(4, legs-2) maybe partial rebate, otherwise loss
                if legs_hit >= max(1, legs-2):
                    # conservative: no profit (0) for partials if mapping missing
                    return 0.0
                return -stake
        except Exception:
            pass

    # 3) Use settled + EV Amount (only as fallback; EV Amount is expected profit not realized)
    if "EV Amount" in row.index and pd.notna(row["EV Amount"]):
        # only use as fallback and only when we do not have 'Settled' or outcome
        # This is not actual realized profit. Use with caution.
        try:
            return float(row["EV Amount"])
        except Exception:
            pass

    # 4) if we have Oddsjam % Chance to Hit and Bet and Settled indicator, we might infer outcome using Legs Hit or Settled
    if "Settled" in row.index and str(row["Settled"]).strip().lower() in ("true", "1", "yes", "y", "settled"):
        # If settled but no explicit profit, try to infer loss (-stake)
        stake = safe_float(row.get("Bet", np.nan))
        if not np.isnan(stake):
            # If "Legs Hit" exists and equals "Legs", consider win; else loss
            if "Legs" in row.index and "Legs Hit" in row.index and pd.notna(row["Legs"]) and pd.notna(row["Legs Hit"]):
                if int(row["Legs"]) == int(row["Legs Hit"]):
                    gross_mult = PAYOUTS.get(int(row["Legs"]), DEFAULT_PAYOUT)
                    return stake * (gross_mult - 1.0)
            return -stake

    return np.nan


def prepare_dataframe(df):

    # --- Filter out unwanted bet types ---
    excluded_types = ["3 Man Non Insured"]
    df = df[~df["Bet Type"].isin(excluded_types)]

    # normalize column names to remove hidden spaces
    df.columns = [c.strip() for c in df.columns]
    # parse date
    if "Entry Date" in df.columns:
        try:
            df["Entry Date"] = pd.to_datetime(df["Entry Date"])
        except Exception:
            pass

    # If there's an explicit "Profit" or "Payout" column we will use it, else compute
    df["Profit"] = df.apply(compute_profit_row, axis=1)

    # Drop rows that weren't settled or where profit cannot be determined (optional)
    if "Settled" in df.columns:
        settled_mask = df["Settled"].astype(str).str.lower().isin(["true", "1", "yes", "y"]) | df["Settled"].isnull() == False
        # keep rows where Settled indicates settled OR profit is not null
        df = df[ (df["Settled"].isnull()) | settled_mask ].copy()

    # sort chronologically if possible
    if "Entry Date" in df.columns:
        df = df.sort_values("Entry Date").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # Fill stake numeric
    df["Stake"] = df.get("Bet", df.get("Stake", np.nan)).astype(float, errors='ignore')
    # If Bet column is non-numeric, coerce
    try:
        df["Stake"] = pd.to_numeric(df["Stake"], errors='coerce')
    except Exception:
        pass

    # create cumulative profit and bankroll
    df["Profit"] = pd.to_numeric(df["Profit"], errors='coerce')
    df["Profit"].fillna(0.0, inplace=True)  # missing profit treated as 0; adjust if you prefer to drop
    df["CumulativeProfit"] = df["Profit"].cumsum()
    df["Bankroll"] = START_BANKROLL + df["CumulativeProfit"]
    # per-bet increments (profit) already present; also compute percent returns relative to stake & bankroll
    df["Return_pct_stake"] = df.apply(lambda r: (r["Profit"] / r["Stake"]) if not np.isnan(r["Stake"]) and r["Stake"]>0 else np.nan, axis=1)
    df["Return_pct_bankroll"] = df["Profit"] / START_BANKROLL

    return df

def estimate_drift_vol(df, use_pct=False):
    """
    Estimate drift and volatility per-step.
    If use_pct==False -> use dollar increments (profit). Model as arithmetic Brownian.
    If use_pct==True  -> use percent returns per bet (relative to bankroll) -> use GBM.
    """
    if use_pct:
        series = df["Return_pct_bankroll"].dropna().values  # returns relative to starting bankroll
    else:
        series = df["Profit"].dropna().values  # dollar profit per bet

    mu = np.mean(series)
    sigma = np.std(series, ddof=1)
    n = len(series)
    return mu, sigma, n

def simulate_arithmetic_brownian(B0, mu, sigma, steps, n_sims, rng):
    """
    Simulate additive Brownian motion: B_t = B0 + mu*t + sigma*W_t
    where W_t is standard Brownian increments (sum of normal(0, sqrt(dt)) scaled)
    Here dt=1 per step so increments ~ N(mu, sigma)
    """
    # simulate increments of size N(mu, sigma)
    increments = rng.normal(loc=mu, scale=sigma, size=(n_sims, steps))
    paths = np.cumsum(increments, axis=1) + B0
    # prepend B0 as t=0
    paths = np.concatenate([np.full((n_sims,1), B0), paths], axis=1)
    return paths

def simulate_gbm(B0, mu, sigma, steps, n_sims, rng):
    """
    Simulate Geometric Brownian Motion using log-returns approximate:
    S_{t+1} = S_t * exp((mu - 0.5*sigma^2) + sigma * Z)
    where mu,sigma are estimated on per-step log-returns (use use_pct True).
    """
    dt = 1.0
    drift = (mu - 0.5 * sigma**2) * dt
    shocks = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_sims, steps))
    paths = np.zeros((n_sims, steps+1))
    paths[:,0] = B0
    for t in range(steps):
        paths[:,t+1] = paths[:,t] * np.exp(drift + sigma * shocks[:,t])
    return paths

def summarize_and_plot(df, paths_arith, paths_gbm, mu_a, sigma_a, mu_g, sigma_g):
    # summarize
    print("\n=== Empirical stats from data ===")
    print(f"Observed bets: {len(df)}")
    print(f"Mean profit per bet (dollars): {df['Profit'].mean():.2f}")
    print(f"Std dev profit per bet (dollars): {df['Profit'].std(ddof=1):.2f}")
    print(f"Mean return per bet (pct of starting bankroll): {df['Return_pct_bankroll'].mean():.4f}")
    print(f"Std dev return per bet (pct): {df['Return_pct_bankroll'].std(ddof=1):.4f}")
    print(f"Skew (profits): {skew(df['Profit'].dropna()):.3f}, Kurtosis: {kurtosis(df['Profit'].dropna()):.3f}")

    # plot real bankroll
    fig, ax = plt.subplots(1,2, figsize=(16,5))
    df.plot(x="Entry Date" if "Entry Date" in df.columns else df.index, y="Bankroll", ax=ax[0], legend=False)
    ax[0].set_title("Actual Bankroll Path (from CSV)")
    ax[0].axhline(START_BANKROLL, color="gray", linestyle="--", label="Start")
    ax[0].set_ylabel("Bankroll")

    # show percentile bands for arithmetic Brownian
    sim_mean = np.mean(paths_arith, axis=0)
    p05 = np.percentile(paths_arith, 5, axis=0)
    p25 = np.percentile(paths_arith, 25, axis=0)
    p50 = np.percentile(paths_arith, 50, axis=0)
    p75 = np.percentile(paths_arith, 75, axis=0)
    p95 = np.percentile(paths_arith, 95, axis=0)

    x = np.arange(paths_arith.shape[1])
    ax[1].plot(x, sim_mean, label="Sim mean (arith)", color="blue")
    ax[1].fill_between(x, p05, p95, color="blue", alpha=0.12, label="5-95% band (arith)")
    ax[1].fill_between(x, p25, p75, color="blue", alpha=0.18, label="25-75% band (arith)")
    # overlay actual end-of-data bankroll as first point and then project future
    # actual end bankroll:
    actual_B0 = START_BANKROLL
    actual_end = df["Bankroll"].iloc[-1]
    ax[1].plot([0, len(df)-1], [actual_B0, actual_end], color="black", linestyle="-", linewidth=2, label="Actual path (to date)")
    ax[1].axhline(actual_end, color="black", linestyle="--", alpha=0.4)
    ax[1].set_title(f"Simulated Future Bankrolls (Arithmetic BM) — {NUM_SIM} sims")
    ax[1].set_xlabel("Steps (per-bet)")
    ax[1].set_ylabel("Bankroll")
    ax[1].legend()

    plt.tight_layout()
    plt.show()

    # risk metrics from arithmetic simulation (future only)
    final_vals = paths_arith[:, -1]
    prob_below_start = np.mean(final_vals < START_BANKROLL) * 100
    prob_below_end = np.mean(final_vals < actual_end) * 100
    print("\n=== Simulation summary (Arithmetic BM, final step) ===")
    print(f"Simulated mean final bankroll: ${final_vals.mean():.2f}")
    print(f"Simulated median final bankroll: ${np.median(final_vals):.2f}")
    print(f"Simulated 5th percentile final bankroll: ${np.percentile(final_vals,5):.2f}")
    print(f"P(final < start bankroll): {prob_below_start:.2f}%")
    print(f"P(final < actual end bankroll): {prob_below_end:.2f}%")

    # GBM summary
    final_gbm = paths_gbm[:, -1]
    print("\n=== Simulation summary (GBM, final step) ===")
    print(f"GBM mean final bankroll: ${final_gbm.mean():.2f}")
    print(f"GBM median final bankroll: ${np.median(final_gbm):.2f}")
    print(f"GBM 5th percentile final bankroll: ${np.percentile(final_gbm,5):.2f}")

def main():
    rng = np.random.default_rng(RNG_SEED)
    df = load_and_inspect(FILE_PATH)
    df_prepared = prepare_dataframe(df)

    # Estimate additive (dollar) drift/vol and geometric (pct) drift/vol
    mu_a, sigma_a, n_a = estimate_drift_vol(df_prepared, use_pct=False)
    mu_g, sigma_g, n_g = estimate_drift_vol(df_prepared, use_pct=True)

    # If there are very few bets, this will be noisy — warn
    if n_a < 10:
        print("WARNING: very few settled bets found (<10) — estimates will be noisy")

    print(f"\nEstimated arithmetic drift (mean profit per bet): {mu_a:.4f}, sigma: {sigma_a:.4f}, n={n_a}")
    print(f"Estimated pct drift (per bet, relative to starting bankroll): {mu_g:.6f}, sigma pct: {sigma_g:.6f}, n={n_g}")

    # Simulate future paths: arithmetic Brownian on dollar profits
    paths_arith = simulate_arithmetic_brownian(df_prepared["Bankroll"].iloc[-1], mu_a, sigma_a, FUTURE_STEPS, NUM_SIM, rng)

    # Simulate GBM using percent returns (use mu_g and sigma_g), start from current bankroll
    paths_gbm = simulate_gbm(df_prepared["Bankroll"].iloc[-1], mu_g, sigma_g, FUTURE_STEPS, NUM_SIM, rng)

    summarize_and_plot(df_prepared, paths_arith, paths_gbm, mu_a, sigma_a, mu_g, sigma_g)

if __name__ == "__main__":
    main()
