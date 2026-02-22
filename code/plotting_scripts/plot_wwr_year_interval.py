import re
import matplotlib.pyplot as plt

# Load the log from a file
log_file_path = '/Users/volkansahin/Desktop/idp-code/segformer_window_wall_ratio_eval_score_year_+_year_interval.txt'

# Updated regex pattern to extract year intervals and MAPE values
pattern = re.compile(r"Year Interval (\d{4}-\d{4}):")
mape_pattern = re.compile(r"Mean Absolute Percentage Error \(MAPE\): ([\d.]+)%")

year_intervals = []
mape_values = []

with open(log_file_path, 'r') as file:
    lines = file.readlines()
    
    current_interval = None
    for line in lines:
        # Check for year interval
        interval_match = pattern.search(line)
        if interval_match:
            current_interval = interval_match.group(1)
        
        # Check for MAPE value
        mape_match = mape_pattern.search(line)
        if mape_match and current_interval:
            mape_value = float(mape_match.group(1))
            year_intervals.append(current_interval)
            mape_values.append(mape_value)
            current_interval = None  # Reset for next interval

# ========== MAPE BY YEAR INTERVAL PLOT ==========
plt.figure(figsize=(14, 8))

# Plot MAPE values
plt.plot(range(len(year_intervals)), mape_values, marker='o', markersize=6, linewidth=2, 
         label='Mean Absolute Percentage Error', color='#2E86AB')

# Highlight the best and worst performing intervals
if mape_values:
    best_idx = mape_values.index(min(mape_values))
    worst_idx = mape_values.index(max(mape_values))
    
    plt.plot(best_idx, mape_values[best_idx], marker='*', markersize=12, color='#28A745', 
             label=f'Best: {year_intervals[best_idx]} ({mape_values[best_idx]:.1f}%)')
    plt.plot(worst_idx, mape_values[worst_idx], marker='X', markersize=10, color='#DC3545', 
             label=f'Worst: {year_intervals[worst_idx]} ({mape_values[worst_idx]:.1f}%)')

# Enhanced title and labels
plt.title("WWR Prediction Error Analysis: MAPE by Construction Year Interval", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("Construction Year Interval", fontsize=14, fontweight='bold')
plt.ylabel("Mean Absolute Percentage Error (%)", fontsize=14, fontweight='bold')

# Set x-axis ticks and labels
plt.xticks(range(len(year_intervals)), year_intervals, rotation=45, fontsize=11)

# More detailed y-axis ticks
if mape_values:
    min_mape = min(mape_values)
    max_mape = max(mape_values)
    mape_range = max_mape - min_mape
    
    # Use normal linear spacing with 8 ticks
    num_ticks = 8
    y_ticks = [min_mape + i * mape_range / (num_ticks - 1) for i in range(num_ticks)]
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
plt.savefig('plots/wwr_prediction_mape_by_year_interval.png', dpi=300, bbox_inches='tight')
print("WWR MAPE by year interval plot saved as 'wwr_prediction_mape_by_year_interval.png'")

# Show plot
plt.show()
