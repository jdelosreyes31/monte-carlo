import argparse

# -----------------------------
# Conversion Helpers
# -----------------------------
def american_to_implied(o):
    """Convert American odds to implied probability (vigged)."""
    if o > 0:
        return 100.0 / (o + 100.0)
    else:
        return abs(o) / (abs(o) + 100.0)

def implied_to_decimal(p):
    return 1.0 / p

def decimal_to_american(dec):
    b = dec - 1.0
    if b >= 1.0:
        return round(b * 100.0, 0)
    else:
        return round(-100.0 / b, 0)

def remove_vig(odds_list):
    """Return per-book no-vig probabilities and odds."""
    implied = [american_to_implied(o) for o in odds_list]
    s = sum(implied)
    no_vig_probs = [p / s for p in implied]
    no_vig_decimal = [implied_to_decimal(p) for p in no_vig_probs]
    no_vig_american = [decimal_to_american(d) for d in no_vig_decimal]
    return implied, no_vig_probs, no_vig_decimal, no_vig_american


# -----------------------------
# Summary
# -----------------------------
def calculate_summary(odds_list):
    implied, no_vig_probs, no_vig_decimal, no_vig_american = remove_vig(odds_list)

    best_line = max(odds_list)
    worst_line = min(odds_list)
    width = abs(best_line - worst_line)

    print("\n--- Market Summary ---")
    print(f"Best line: {best_line:+}")
    print(f"Worst line: {worst_line:+}")
    print(f"Market width: {width:+}")
    print("No-vig odds per outcome:", no_vig_american)


# -----------------------------
# Kelly + EV (per-book no-vig)
# -----------------------------
def calculate_kelly(odds_list, bankroll):
    implied, no_vig_probs, no_vig_decimal, no_vig_american = remove_vig(odds_list)

    best_line = max(odds_list)
    best_idx = odds_list.index(best_line)
    p_true = no_vig_probs[best_idx]  # <-- Use per-book no-vig probability for best line

    # Offered odds → decimal payout ratio "b"
    if best_line > 0:
        dec_offered = 1 + best_line / 100.0
    else:
        dec_offered = 1 + 100.0 / abs(best_line)
    b = dec_offered - 1.0

    # Kelly fraction
    f_full = (b * p_true - (1 - p_true)) / b
    f_full = max(f_full, 0)
    f_half = f_full / 2

    full_kelly_bet = bankroll * f_full
    half_kelly_bet = bankroll * f_half

    # EV calculation using per-book no-vig probability
    ev = p_true * b - (1 - p_true)
    ev_pct = ev * 100

    fair_no_vig = decimal_to_american(1 / p_true)

    print("\n--- Kelly Criterion (Per-Book No-Vig) ---")
    print(f"No-vig probability for best line: {p_true:.4%}")
    print(f"No-vig fair odds for best line: {fair_no_vig:+}")
    print(f"Best available line: {best_line:+}")
    print(f"Market width: {abs(max(odds_list)-min(odds_list)):+}")
    print(f"Expected Value: {ev_pct:+.2f}%")
    print(f"Full Kelly fraction: {f_full:.4%} → Bet ${full_kelly_bet:.2f}")
    print(f"Half Kelly fraction: {f_half:.4%} → Bet ${half_kelly_bet:.2f}")


# -----------------------------
# Arbitrage
# -----------------------------
def check_arbitrage(odds_a, odds_b, bankroll):
    def to_decimal(odds):
        if odds > 0:
            return 1 + (odds / 100)
        else:
            return 1 + (100 / abs(odds))

    dec_a = to_decimal(odds_a)
    dec_b = to_decimal(odds_b)

    imp_a = 1 / dec_a
    imp_b = 1 / dec_b
    arb_total = imp_a + imp_b

    print("\n--- Arbitrage Check ---")
    if arb_total < 1:
        profit_pct = (1 - arb_total) * 100
        stake_a = bankroll * (imp_b / arb_total)
        stake_b = bankroll * (imp_a / arb_total)
        guaranteed_profit = bankroll * (1 - arb_total)

        print(f"✅ Arbitrage found!")
        print(f"Total investment: ${bankroll:.2f}")
        print(f"Stake A (odds {odds_a:+}): ${stake_a:.2f}")
        print(f"Stake B (odds {odds_b:+}): ${stake_b:.2f}")
        print(f"Guaranteed profit: ${guaranteed_profit:.2f} ({profit_pct:.2f}%)")
    else:
        print("❌ No arbitrage opportunity found.")


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kelly, EV, and No-Vig Calculator")
    parser.add_argument("--odds", nargs="+", type=float, help="List of American odds")
    parser.add_argument("--bankroll", type=float, required=True, help="Current bankroll in dollars")
    parser.add_argument("--arb", nargs=2, type=float, help="Two opposing odds for arbitrage check")
    parser.add_argument("--summary", action="store_true", help="Only print summary")

    args = parser.parse_args()

    if args.odds:
        if args.summary:
            calculate_summary(args.odds)
        else:
            calculate_kelly(args.odds, args.bankroll)

    if args.arb:
        check_arbitrage(args.arb[0], args.arb[1], args.bankroll)
