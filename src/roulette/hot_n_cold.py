import numpy as np
import matplotlib.pyplot as plt

# --- PARAMETERS ---
num_trials = 100_000
num_spins = 100
bet_per_number = 2
start_bankroll = 250
target_bankroll = 500
payout = 36
walk_away_at_target = False  # toggle: True = walk-away mode, False = aggressive mode

# --- Wheel & system setup ---
wheel_numbers = np.arange(0, 38)
system_numbers = np.array([1, 27, 2, 8, 10, 11, 7, 4, 33, 14, 16, 32, 17, 26, 29])
hot_numbers = np.array([27, 2, 10, 26, 7])
cold_numbers = np.array([31, 19, 12, 15, 34])

# --- Probability adjustments ---
prob = np.ones(len(wheel_numbers)) / len(wheel_numbers)
prob[hot_numbers] *= 1.4
prob[cold_numbers] *= 0.25
prob /= prob.sum()

# --- Monte Carlo Simulation ---
final_bankrolls = []
time_to_target = []
time_to_ruin = []

for trial in range(num_trials):
    bankroll = start_bankroll
    target_hit = None
    ruin_hit = None

    for spin in range(1, num_spins + 1):
        bankroll -= len(system_numbers) * bet_per_number
        spin_result = np.random.choice(wheel_numbers, p=prob)
        if spin_result in system_numbers:
            bankroll += payout * bet_per_number

        # Track first time hitting target
        if target_hit is None and bankroll >= target_bankroll:
            target_hit = spin
            if walk_away_at_target:
                bankroll = target_bankroll
                break  # stop trial if walk-away mode

        # Track first time hitting 0
        if ruin_hit is None and bankroll <= 0:
            ruin_hit = spin
            if walk_away_at_target:
                bankroll = 0
                break  # stop trial if walk-away mode

    final_bankrolls.append(bankroll)
    time_to_target.append(target_hit if target_hit is not None else np.nan)
    time_to_ruin.append(ruin_hit if ruin_hit is not None else np.nan)

final_bankrolls = np.array(final_bankrolls)
time_to_target = np.array(time_to_target)
time_to_ruin = np.array(time_to_ruin)

# --- Core stats ---
mean_bankroll = np.mean(final_bankrolls)
median_bankroll = np.median(final_bankrolls)
p_positive = np.mean(final_bankrolls > start_bankroll)
p_ruin = np.mean(final_bankrolls <= 0)
avg_time_to_target = np.nanmean(time_to_target)
avg_time_to_ruin = np.nanmean(time_to_ruin)

# --- Percentile & extremes ---
percentiles = np.percentile(final_bankrolls, [5, 75, 95])
min_target = np.nanmin(time_to_target)
max_target = np.nanmax(time_to_target)
min_ruin = np.nanmin(time_to_ruin)
max_ruin = np.nanmax(time_to_ruin)

# --- OUTPUT ---
print("\n🎯 SYSTEM SETTINGS")
print(f"Core system (15 numbers): {system_numbers}")
print(f"🔥 Hot numbers (+EV bias): {hot_numbers}")
print(f"❄️ Cold numbers (reduced prob): {cold_numbers}")
print(f"Walk-away at target: {walk_away_at_target}")

print("\n📊 SIMULATION RESULTS")
print(f"Mean final bankroll: ${mean_bankroll:.2f}")
print(f"Median final bankroll: ${median_bankroll:.2f}")
print(f"5th percentile: ${percentiles[0]:.2f}")
print(f"75th percentile: ${percentiles[1]:.2f}")
print(f"95th percentile: ${percentiles[2]:.2f}")
print(f"P(ending > start): {p_positive*100:.2f}%")
print(f"P(ruin ≤ 0): {p_ruin*100:.2f}%")
print(f"Avg spins to reach ${target_bankroll}: {avg_time_to_target:.1f}")
print(f"Avg spins to reach $0: {avg_time_to_ruin:.1f}")
print(f"Fastest spin to reach target: {min_target:.0f}")
print(f"Slowest spin to reach target: {max_target:.0f}")
print(f"Fastest spin to reach ruin: {min_ruin:.0f}")
print(f"Slowest spin to reach ruin: {max_ruin:.0f}")

# --- Plot ---
plt.figure(figsize=(10,5))
plt.hist(final_bankrolls, bins=60, color='skyblue', alpha=0.7)
plt.axvline(np.mean(final_bankrolls), color='red', linestyle='--', linewidth=2, label=f"Mean = ${mean_bankroll:.2f}")
plt.axvline(np.median(final_bankrolls), color='orange', linestyle='--', linewidth=2, label=f"Median = ${median_bankroll:.2f}")
plt.axvline(start_bankroll, color='green', linestyle='-', linewidth=2, label=f"Start = ${start_bankroll}")
plt.axvline(target_bankroll, color='purple', linestyle=':', linewidth=2, label=f"Target = ${target_bankroll}")
plt.title("Final Bankroll Distribution")
plt.xlabel("Final Bankroll ($)")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.2)
plt.show()
