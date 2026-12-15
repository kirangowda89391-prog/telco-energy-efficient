import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# TELCO ENERGY OPTIMIZATION SYSTEM
# ==========================================

print("=" * 55)
print("       TELCO ENERGY OPTIMIZATION SYSTEM")
print("=" * 55)

# 1. HOURLY ENERGY CONSUMPTION DATA (kWh)
hours = np.arange(24)

energy_consumption = np.array([
    45, 42, 40, 38, 37, 40,
    48, 55, 60, 65, 70, 75,
    78, 80, 76, 72, 75, 85,
    90, 95, 88, 75, 60, 50
], dtype=float)

# 2. SOLAR ENERGY GENERATION DATA (kWh)
solar_generation = np.array([
    0, 0, 0, 0, 0, 5,
    15, 30, 45, 60, 70, 80,
    85, 80, 70, 55, 35, 15,
    5, 0, 0, 0, 0, 0
], dtype=float)

# 3. BATTERY CONFIGURATION
battery_capacity = 100.0       # kWh
max_charge_power = 25.0        # kW
max_discharge_power = 25.0     # kW
charge_efficiency = 0.95
discharge_efficiency = 0.95

initial_battery = 50.0         # kWh
battery_level = initial_battery

# 4. ELECTRICITY TARIFF
normal_tariff = 6.0            # Rs per kWh
peak_tariff = 9.0              # Rs per kWh

peak_hours = list(range(18, 22))

# ==========================================
# 5. BASELINE ENERGY CALCULATION
# ==========================================

baseline_grid = energy_consumption.copy()

baseline_cost = 0

for i in range(24):
    tariff = peak_tariff if i in peak_hours else normal_tariff
    baseline_cost += baseline_grid[i] * tariff

# ==========================================
# 6. ENERGY OPTIMIZATION
# ==========================================

grid_import = np.zeros(24)
battery_charge = np.zeros(24)
battery_discharge = np.zeros(24)
battery_soc = np.zeros(24)
solar_used = np.zeros(24)
solar_export = np.zeros(24)

for i in range(24):

    load = energy_consumption[i]
    solar = solar_generation[i]

    # Solar energy supplies the load first
    solar_used[i] = min(load, solar)

    remaining_load = load - solar_used[i]
    solar_surplus = solar - solar_used[i]

    # Charge battery using excess solar energy
    available_space = battery_capacity - battery_level

    charge = min(
        solar_surplus,
        max_charge_power,
        available_space / charge_efficiency
    )

    battery_level += charge * charge_efficiency

    battery_charge[i] = charge
    solar_export[i] = solar_surplus - charge

    # Discharge battery during peak hours
    if i in peak_hours and remaining_load > 0:

        available_energy = battery_level * discharge_efficiency

        discharge = min(
            remaining_load,
            max_discharge_power,
            available_energy
        )

        battery_level -= discharge / discharge_efficiency

        battery_discharge[i] = discharge
        remaining_load -= discharge

    # Remaining demand is supplied by the electricity grid
    grid_import[i] = remaining_load

    battery_soc[i] = battery_level

# ==========================================
# 7. OPTIMIZED COST CALCULATION
# ==========================================

optimized_cost = 0

for i in range(24):

    tariff = peak_tariff if i in peak_hours else normal_tariff

    optimized_cost += grid_import[i] * tariff

# ==========================================
# 8. ENERGY SAVINGS CALCULATION
# ==========================================

energy_before = np.sum(baseline_grid)
energy_after = np.sum(grid_import)

energy_saved = energy_before - energy_after

energy_saving_percentage = (
    energy_saved / energy_before
) * 100

cost_saved = baseline_cost - optimized_cost

cost_saving_percentage = (
    cost_saved / baseline_cost
) * 100

solar_total = np.sum(solar_used)
battery_total = np.sum(battery_discharge)

# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\nENERGY CONSUMPTION RESULTS")
print("-" * 45)

print(f"Total Energy Demand     : {energy_before:.2f} kWh")
print(f"Solar Energy Used       : {solar_total:.2f} kWh")
print(f"Battery Energy Supplied : {battery_total:.2f} kWh")
print(f"Grid Energy Before      : {energy_before:.2f} kWh")
print(f"Grid Energy After       : {energy_after:.2f} kWh")

print("\nENERGY SAVINGS")
print("-" * 45)

print(f"Energy Saved            : {energy_saved:.2f} kWh")
print(f"Energy Saving           : {energy_saving_percentage:.2f}%")

print("\nCOST ANALYSIS")
print("-" * 45)

print(f"Cost Before Optimization: Rs. {baseline_cost:.2f}")
print(f"Cost After Optimization : Rs. {optimized_cost:.2f}")
print(f"Total Cost Saved        : Rs. {cost_saved:.2f}")
print(f"Cost Saving Percentage  : {cost_saving_percentage:.2f}%")

print("\nBATTERY STATUS")
print("-" * 45)

print(f"Initial Battery Level   : {initial_battery:.2f} kWh")
print(f"Final Battery Level     : {battery_level:.2f} kWh")

# ==========================================
# 10. VISUALIZATION
# ==========================================

plt.figure(figsize=(14, 10))

# Graph 1: Energy Demand and Solar Generation
plt.subplot(2, 2, 1)

plt.plot(
    hours,
    energy_consumption,
    marker='o',
    label='Energy Demand'
)

plt.plot(
    hours,
    solar_generation,
    marker='s',
    label='Solar Generation'
)

plt.title("Energy Demand vs Solar Generation")
plt.xlabel("Hour")
plt.ylabel("Energy (kWh)")
plt.legend()
plt.grid(True)

# Graph 2: Grid Energy Comparison
plt.subplot(2, 2, 2)

plt.plot(
    hours,
    baseline_grid,
    label='Before Optimization',
    marker='o'
)

plt.plot(
    hours,
    grid_import,
    label='After Optimization',
    marker='s'
)

plt.title("Grid Energy Consumption Comparison")
plt.xlabel("Hour")
plt.ylabel("Energy (kWh)")
plt.legend()
plt.grid(True)

# Graph 3: Battery State of Charge
plt.subplot(2, 2, 3)

plt.plot(
    hours,
    battery_soc,
    color='green',
    marker='o'
)

plt.axhline(
    battery_capacity,
    linestyle='--',
    label='Maximum Capacity'
)

plt.title("Battery State of Charge")
plt.xlabel("Hour")
plt.ylabel("Battery Energy (kWh)")
plt.legend()
plt.grid(True)

# Graph 4: Cost Comparison
plt.subplot(2, 2, 4)

categories = ['Before Optimization', 'After Optimization']
costs = [baseline_cost, optimized_cost]

plt.bar(categories, costs)

plt.title("Electricity Cost Comparison")
plt.ylabel("Cost (Rs.)")
plt.grid(axis='y')

plt.tight_layout()

plt.savefig("telco_energy_results.png", dpi=300)

plt.show()

print("\nOptimization completed successfully!")
print("Graph saved as telco_energy_results.png")

print("=" * 55)
