import re
import matplotlib.pyplot as plt

# Load the log from a file
log_file_path = '/Users/volkansahin/Desktop/idp-code/train-logs-years/**google_vit_base_patch16_224_in21k_year_maeSmooth_adamW_cmplx_b64.txt'

# Updated regex pattern to extract epoch, training loss, and validation loss (regression task)
pattern = re.compile(r"Epoch \[(\d+)/\d+\], Training Loss: ([\d.]+), Validation Loss: ([\d.]+)")

epochs = []
train_losses = []
val_losses = []

with open(log_file_path, 'r') as file:
    for line in file:
        match = pattern.search(line)
        if match:
            epoch = int(match.group(1))
            train_loss = float(match.group(2))
            val_loss = float(match.group(3))
            # Only include epochs starting from 5
            if epoch >= 11:
                epochs.append(epoch)
                train_losses.append(train_loss)
                val_losses.append(val_loss)

# ========== LOSS PLOT FOR REGRESSION TASK ==========
plt.figure(figsize=(12, 8))

# Plot loss
plt.plot(epochs, train_losses, marker='o', markersize=4, linewidth=2, label='Training Loss', color='#2E86AB')
plt.plot(epochs, val_losses, marker='s', markersize=4, linewidth=2, label='Validation Loss', color='#A23B72')

# Enhanced title and labels for loss
plt.title("Google ViT Construction Year Task Training and Validation Loss per Epoch", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("Epoch", fontsize=14, fontweight='bold')
plt.ylabel("Loss", fontsize=14, fontweight='bold')

# More detailed x-axis ticks for loss plot
if epochs:
    max_epoch = max(epochs)
    min_epoch = min(epochs)
    
    # Set x-axis ticks to show every epoch if <= 50 epochs, otherwise every 5th epoch
    if max_epoch <= 50:
        x_ticks = range(min_epoch, max_epoch + 1, 1)
    else:
        x_ticks = range(min_epoch, max_epoch + 1, 5)
    
    plt.xticks(x_ticks, fontsize=12)

# More detailed y-axis ticks for loss
if train_losses and val_losses:
    all_losses = train_losses + val_losses
    min_loss = min(all_losses)
    max_loss = max(all_losses)
    loss_range = max_loss - min_loss
    
    # Use normal linear spacing with 8 ticks
    num_ticks = 8
    y_ticks = [min_loss + i * loss_range / (num_ticks - 1) for i in range(num_ticks)]
    plt.yticks(y_ticks, [f'{tick:.1f}' for tick in y_ticks], fontsize=12)

# Enhanced legend for loss plot
plt.legend(fontsize=12, loc='upper right', frameon=True, shadow=True, fancybox=True)

# Enhanced grid for loss plot
plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
plt.minorticks_on()
plt.grid(which='minor', alpha=0.1, linestyle=':', linewidth=0.5)

# Adjust layout and margins
plt.tight_layout()

# Save the loss plot
plt.savefig('plots/google_vit_base_patch16_224_in21k_year_maeSmooth_adamW_cmplx_b64.png', dpi=300, bbox_inches='tight')
print("Loss plot saved as 'years_regression_loss.png'")

# Show loss plot
plt.show()
