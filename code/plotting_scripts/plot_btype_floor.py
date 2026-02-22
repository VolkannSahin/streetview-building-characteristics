import re
import matplotlib.pyplot as plt

# Load the log from a file
log_file_path = "/Users/volkansahin/Desktop/idp-code/dinov2_btype_NoOffice_b64_V2_lr0.0001_NoUnf/dinov2_btype_NoOffice_b64_V2_lr0.0001_NoUnf.txt"

# Updated regex pattern to extract epoch, training loss, training accuracy, validation loss, and validation accuracy
pattern = re.compile(r"Epoch \[(\d+)/\d+\], Training Loss: ([\d.]+), Training Accuracy: ([\d.]+)%, Validation Loss: ([\d.]+), Validation Accuracy: ([\d.]+)%")

epochs = []
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

with open(log_file_path, 'r') as file:
    for line in file:
        match = pattern.search(line)
        if match:
            epoch = int(match.group(1))
            train_loss = float(match.group(2))
            train_accuracy = float(match.group(3))
            val_loss = float(match.group(4))
            val_accuracy = float(match.group(5))
            epochs.append(epoch)
            train_losses.append(train_loss)
            train_accuracies.append(train_accuracy)
            val_losses.append(val_loss)
            val_accuracies.append(val_accuracy)

# ========== FIRST PLOT: LOSS ==========
plt.figure(figsize=(12, 8))

# Plot loss
plt.plot(epochs, train_losses, marker='o', markersize=4, linewidth=2, label='Training Loss', color='#2E86AB')
plt.plot(epochs, val_losses, marker='s', markersize=4, linewidth=2, label='Validation Loss', color='#A23B72')

# Enhanced title and labels for loss
plt.title("DINOv2 Residential Building Classifier: Loss per Epoch", fontsize=16, fontweight='bold', pad=20)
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
    
    # Create more granular y-axis ticks
    num_ticks = 15
    y_ticks = [min_loss + i * loss_range / (num_ticks - 1) for i in range(num_ticks)]
    plt.yticks(y_ticks, [f'{tick:.3f}' for tick in y_ticks], fontsize=12)

# Enhanced legend for loss plot
plt.legend(fontsize=12, loc='lower left', frameon=True, shadow=True, fancybox=True)

# Enhanced grid for loss plot
plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
plt.minorticks_on()
plt.grid(which='minor', alpha=0.1, linestyle=':', linewidth=0.5)

# Adjust layout and margins
plt.tight_layout()

# Save the loss plot
plt.savefig('plots/dinov2_btype_NoOffice_b64_V2_lr0.0001_NoUnf_loss.png', dpi=300, bbox_inches='tight')
print("Loss plot saved as 'dinov2_btypes_sgd_b32_V2_NoUnf_drp04_loss.png'")

# Show loss plot
plt.show()

# ========== SECOND PLOT: ACCURACY ==========
plt.figure(figsize=(12, 8))

# Plot accuracy
plt.plot(epochs, train_accuracies, marker='o', markersize=4, linewidth=2, label='Training Accuracy', color='#F18F01')
plt.plot(epochs, val_accuracies, marker='s', markersize=4, linewidth=2, label='Validation Accuracy', color='#C73E1D')

# Enhanced title and labels for accuracy
plt.title("DINOv2 Residential Building Classifier: Accuracy per Epoch", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("Epoch", fontsize=14, fontweight='bold')
plt.ylabel("Accuracy (%)", fontsize=14, fontweight='bold')

# More detailed x-axis ticks for accuracy plot
if epochs:
    plt.xticks(x_ticks, fontsize=12)

# More detailed y-axis ticks for accuracy
if train_accuracies and val_accuracies:
    all_accuracies = train_accuracies + val_accuracies
    min_acc = min(all_accuracies)
    max_acc = max(all_accuracies)
    acc_range = max_acc - min_acc
    
    # Create more granular y-axis ticks for accuracy
    num_ticks = 15
    y_ticks_acc = [min_acc + i * acc_range / (num_ticks - 1) for i in range(num_ticks)]
    plt.yticks(y_ticks_acc, [f'{tick:.1f}' for tick in y_ticks_acc], fontsize=12)

# Enhanced legend for accuracy plot
plt.legend(fontsize=12, loc='lower right', frameon=True, shadow=True, fancybox=True)

# Enhanced grid for accuracy plot
plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
plt.minorticks_on()
plt.grid(which='minor', alpha=0.1, linestyle=':', linewidth=0.5)

# Adjust layout and margins
plt.tight_layout()

# Save the accuracy plot
plt.savefig('plots/dinov2_btype_NoOffice_b64_V2_lr0.0001_NoUnf_loss_accuracy.png', dpi=300, bbox_inches='tight')
print("Accuracy plot saved as 'dinov2_btype_NoOffice_b64_V2_lr0.0001_NoUnf_accuracy.png'")

# Show accuracy plot
plt.show()
