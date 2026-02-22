import re
import matplotlib.pyplot as plt

# Load the log from a file
log_file_path = '/Users/volkansahin/Desktop/idp-code/segformer_window_wall_ratio_eval_score_year_+_year_interval_just_types.txt'

# Updated regex pattern to extract building types and their MAPE values
building_type_pattern = re.compile(r"- INFO - (\w+):$")
mape_pattern = re.compile(r"- INFO -\s+Average MAPE across \d+ intervals: ([\d.]+)% \(±([\d.]+)%\)")

building_types = []
mape_values = []
mape_std_devs = []

with open(log_file_path, 'r') as file:
    lines = file.readlines()
    
    current_building_type = None
    for line in lines:
        line = line.strip()
        print(f"Processing line: {line}")  # Debug line
        
        # Check for building type
        building_match = building_type_pattern.search(line)
        if building_match:
            current_building_type = building_match.group(1)
            print(f"Found building type: {current_building_type}")  # Debug line
        
        # Check for MAPE value
        mape_match = mape_pattern.search(line)
        if mape_match and current_building_type:
            mape_value = float(mape_match.group(1))
            mape_std = float(mape_match.group(2))
            building_types.append(current_building_type)
            mape_values.append(mape_value)
            mape_std_devs.append(mape_std)
            print(f"Found MAPE for {current_building_type}: {mape_value}% (±{mape_std}%)")  # Debug line
            current_building_type = None  # Reset for next building type

print(f"Final results: {building_types}, {mape_values}, {mape_std_devs}")  # Debug line

# ========== MAPE BY BUILDING TYPE PLOT ==========
plt.figure(figsize=(12, 8))

# Create bar plot without error bars
bars = plt.bar(building_types, mape_values, 
               color=['#2E86AB', '#A23B72', '#F18F01'], 
               alpha=0.8, edgecolor='black', linewidth=1.2)

# Highlight the best and worst performing building types
if mape_values:
    best_idx = mape_values.index(min(mape_values))
    worst_idx = mape_values.index(max(mape_values))
    
    # Add labels on top of bars
    for i, (building_type, mape) in enumerate(zip(building_types, mape_values)):
        plt.text(i, mape + 1, f'{mape:.1f}%', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Highlight best and worst
        if i == best_idx:
            bars[i].set_color('#28A745')  # Green for best
        elif i == worst_idx:
            bars[i].set_color('#DC3545')  # Red for worst

# Enhanced title and labels
plt.title("WWR Prediction Error Analysis: MAPE by Building Type", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("Building Type", fontsize=14, fontweight='bold')
plt.ylabel("Mean Absolute Percentage Error (%)", fontsize=14, fontweight='bold')

# Set x-axis ticks and labels
plt.xticks(range(len(building_types)), building_types, fontsize=12)

# More detailed y-axis ticks
if mape_values:
    max_value = max(mape_values)
    plt.ylim(0, max_value * 1.15)  # Add some space at the top for labels
    
    # Create y-axis ticks
    y_max = max_value * 1.1
    num_ticks = 8
    y_ticks = [i * y_max / (num_ticks - 1) for i in range(num_ticks)]
    plt.yticks(y_ticks, [f'{tick:.1f}' for tick in y_ticks], fontsize=12)

# Enhanced grid
plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='y')

# Add legend explaining colors
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor='#28A745', label='EFH - Best Performance'),
    plt.Rectangle((0,0),1,1, facecolor='#DC3545', label='RH - Worst Performance'),
    plt.Rectangle((0,0),1,1, facecolor='#2E86AB', label='DHH')
]
# plt.legend(handles=legend_elements, fontsize=12, loc='lower right', frameon=True, shadow=True, fancybox=True)

# Adjust layout and margins
plt.tight_layout()

# Save the plot
plt.savefig('plots/wwr_prediction_mape_by_building_type.png', dpi=300, bbox_inches='tight')
print("WWR MAPE by building type plot saved as 'wwr_prediction_mape_by_building_type.png'")

# Show plot
plt.show()
