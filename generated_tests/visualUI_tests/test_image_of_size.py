import matplotlib.pyplot as plt
fig, ax = plt.subplots()
import numpy as np
try:
    ax.imshow(np.empty((0, 0)))
    plt.show()
except ValueError as e:
    print("Expected error for empty image:", e)