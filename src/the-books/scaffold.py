import argparse

# ---------------------------
# Global Settings
# ---------------------------
FEE = 0.50             # fixed fee per bet
MIN_NET_PROFIT = 1.50  # minimum actual profit after fee

# Choose your global Kelly sizing mode:
# "full", "half", or "quarter"
SIZING_MODE = "half"
# ---------------------------


def calculate_summary(odds_list):
    """Prints only width, best/worst line, and fair odds."""
    implied_probs = []
    for o in odds_list:
        if o > 0:
            implied_probs.append(100 / (o + 100))
        else:
            implied_probs.append(abs(o) / (abs(o) + 100))

    p_true = sum(implied_probs) / len(implied_probs)
    fair_odds = (1 / p_true - 1) * 100

    best_line = max(odds_list)
    worst_line = min(odds_list)
    width = abs(best_line - worst_line)

    print("\n--- Market Summary ---")
    print(f"True probability (avg): {p_true:.4%}")
    print(f"Fair odds: {fair_odds:+.0f}")
    print(f"Market width: {width:+}")
    print(f"Best line: {best_line:+}")
    print(f"Worst line: {worst_line:+}")


def calculate_kelly(odds_list, bankroll):
    """Calculates Kelly sizing and checks actual profit threshold."""
    
    # --- Implied Probabilities ---
    implied_probs = []
    for o in odds_list:
        if o > 0:
            implied_probs.append(100 / (o + 100))
        else:
            implied_probs.append(abs(o) / (abs(o) + 100))
    
    p_true = sum(implied_probs) / len(implied_probs)
    q_true = 1 - p_true
    fair_odds = (1 / p_true - 1) * 100

    best_line = max(odds_list)
    worst_line = min(odds_list)
    width = abs(best_line - worst_line)

    # --- Convert line to decimal b value for Kelly ---
    if best_line > 0:
        b = best_line / 100
        payout_ratio = best_line / 100  # net win per $1
        decimal_multiplier = 1 + payout_ratio
    else:
        b = 100 / abs(best_line)
        payout_ratio = 100 / abs(best_line)
        decimal_multiplier = 1 + payout_ratio

    f_full = max((b * p_true - q_true) / b, 0)
    f_half = f_full / 2
    f_quarter = f_full / 4

    full_kelly_bet = bankroll * f_full
    half_kelly_bet = bankroll * f_half
    quarter_kelly_bet = bankroll * f_quarter

    # --- EV of the bet with best available line ---
    ev = (p_true * payout_ratio) - (1 - p_true)
    ev_pct = ev * 100

    expected_profit_full = full_kelly_bet * ev - FEE
    expected_profit_half = half_kelly_bet * ev - FEE
    expected_profit_quarter = quarter_kelly_bet * ev - FEE

    # Print core Kelly results
    print("\n--- Kelly Criterion ---")
    print(f"True probability (avg): {p_true:.4%}")
    print(f"Fair odds: {fair_odds:+.0f}")
    print(f"Best available line: {best_line:+}")
    print(f"Market width: {width:+}")
    print(f"Expected Value: {ev_pct:+.2f}%")

    print(f"\nFull Kelly fraction:    {f_full:.4%} → Bet ${full_kelly_bet:.2f} → Net Profit (EV-based): ${expected_profit_full:.2f}")
    print(f"Half Kelly fraction:    {f_half:.4%} → Bet ${half_kelly_bet:.2f} → Net Profit (EV-based): ${expected_profit_half:.2f}")
    print(f"Quarter Kelly fraction: {f_quarter:.4%} → Bet ${quarter_kelly_bet:.2f} → Net Profit (EV-based): ${expected_profit_quarter:.2f}")

    # --- Select sizing mode ---
    sizing_map = {
        "full": (full_kelly_bet, expected_profit_full),
        "half": (half_kelly_bet, expected_profit_half),
        "quarter": (quarter_kelly_bet, expected_profit_quarter),
    }

    bet_amount, _ = sizing_map[SIZING_MODE.lower()]

    # --- Actual Profit if Bet Wins ---
    actual_profit = bet_amount * payout_ratio - FEE

    print("\n--- Fee-Adjusted Bet Assessment (Actual Profit) ---")
    print(f"Global sizing mode: {SIZING_MODE.upper()}")
    print(f"Fixed Fee per Bet: ${FEE:.2f}")
    print(f"Minimum acceptable actual profit: ${MIN_NET_PROFIT:.2f}")
    print(f"Actual profit if bet wins: ${actual_profit:.2f}")

    if actual_profit >= MIN_NET_PROFIT:
        print("Bet Worth Making: ✅ YES (Meets actual profit threshold)")
    else:
        print("Bet Worth Making: ❌ NO (Fails actual profit threshold)")


def check_arbitrage(odds_a, odds_b, bankroll):
    """Checks if two opposing bets create an arbitrage opportunity."""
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kelly, EV, Summary, and Arbitrage Calculator")
    parser.add_argument("--odds", nargs="+", type=float,
                        help="List of American odds")
    parser.add_argument("--bankroll", type=float, required=True,
                        help="Current bankroll in dollars")
    parser.add_argument("--arb", nargs=2, type=float,
                        help="Two opposing odds for arbitrage check")
    parser.add_argument("--summary", action="store_true",
                        help="Only print fair odds and market width")

    args = parser.parse_args()

    if args.odds:
        if args.summary:
            calculate_summary(args.odds)
        else:
            calculate_kelly(args.odds, args.bankroll)

    if args.arb:
        check_arbitrage(args.arb[0], args.arb[1], args.bankroll)
