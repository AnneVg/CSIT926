import matplotlib.pyplot as plt
import numpy as np

# Generate random data for subplots
x = np.linspace(0, 10, 100)
y1 = np.sin(x)
y2 = np.cos(x)
y3 = np.tan(x)

# Create subplots with line plots
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(12, 4))

axes[0].plot(x, y1, color="blue", label="sin(x)")
axes[1].plot(x, y2, color="green", label="cos(x)")
axes[2].plot(x, y3, color="orange", label="tan(x)")

# Add titles and legends
axes[0].set_title("Sine Function")
axes[1].set_title("Cosine Function")
axes[2].set_title("Tangent Function")

for ax in axes:
    ax.legend()

# Adjust layout for better spacing
plt.tight_layout()

# Display the figure
plt.show()
