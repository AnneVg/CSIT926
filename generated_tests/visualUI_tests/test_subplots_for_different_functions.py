import matplotlib.pyplot as plt
import numpy as np

# Creating subplots
fig, ax = plt.subplots(2, 2)

# Generating data
x = np.linspace(0, 10, 1000)

# Plot functions with different styles
ax[0, 0].plot(x, np.sin(x), "r-.", label="sin(x)")
ax[0, 1].plot(x, np.cos(x), "g--", label="cos(x)")
ax[1, 0].plot(x, np.tan(x), "y-", label="tan(x)")
ax[1, 1].plot(x, np.sinc(x), "c.-", label="sinc(x)")

# Adding legends and showing the figure
for axes in ax.flat:
    axes.legend()
plt.tight_layout()
plt.show()
