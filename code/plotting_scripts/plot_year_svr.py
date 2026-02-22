import re
import matplotlib.pyplot as plt
import numpy as np

# Load the log from a file
log_file_path = "/Users/volkansahin/Desktop/idp-code/SVR/SVR-DINOv2B/svr_with_dinov2_vitb14.txt"

# Updated regex pattern to extract C values and validation MAE
pattern = re.compile(r"SVR with C=([\d.]+), Validation MAE: ([\d.]+) years")

c_values = []
val_maes = []

with open(log_file_path, 'r') as file:
    for line in file:
        match = pattern.search(line)
        if match:
            c_value = float(match.group(1))
            val_mae = float(match.group(2))
            c_values.append(c_value)
            val_maes.append(val_mae)

# ========== SVR HYPERPARAMETER TUNING PLOT ==========
plt.figure(figsize=(12, 8))

# Plot MAE vs C values
plt.plot(c_values, val_maes, marker='o', markersize=6, linewidth=2, label='Validation MAE', color='#2E86AB')

# Highlight the best C value
if c_values and val_maes:
    best_idx = np.argmin(val_maes)
    best_c = c_values[best_idx]
    best_mae = val_maes[best_idx]
    
    plt.plot(best_c, best_mae, marker='*', markersize=12, color='#A23B72', label=f'Best C={best_c:.0f} (MAE={best_mae:.2f})')

# Enhanced title and labels
plt.title("SVR Hyperparameter Tuning For The Construction Year Task: Validation MAE vs C Parameter", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("C Parameter", fontsize=14, fontweight='bold')
plt.ylabel("Validation MAE (years)", fontsize=14, fontweight='bold')

# Use log scale for x-axis since C values span several orders of magnitude
plt.xscale('log')

# More detailed x-axis ticks
plt.xticks(c_values, [f'{c:.0f}' if c >= 1 else f'{c:.1f}' for c in c_values], fontsize=12)

# More detailed y-axis ticks
if val_maes:
    min_mae = min(val_maes)
    max_mae = max(val_maes)
    mae_range = max_mae - min_mae
    
    # Use normal linear spacing with 8 ticks
    num_ticks = 8
    y_ticks = [min_mae + i * mae_range / (num_ticks - 1) for i in range(num_ticks)]
    plt.yticks(y_ticks, [f'{tick:.1f}' for tick in y_ticks], fontsize=12)

# Enhanced legend
plt.legend(fontsize=12, loc='upper right', frameon=True, shadow=True, fancybox=True)

# Enhanced grid
plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
plt.minorticks_on()
plt.grid(which='minor', alpha=0.1, linestyle=':', linewidth=0.5)

# Adjust layout and margins
plt.tight_layout()

# Save the plot
plt.savefig('plots/svr_hyperparameter_tuning_dinov2_vit.png', dpi=300, bbox_inches='tight')
print("SVR hyperparameter tuning fplot saved as 'svr_hyperparameter_tuning_dinov2_vit.png'")

# Show plot
plt.show()
