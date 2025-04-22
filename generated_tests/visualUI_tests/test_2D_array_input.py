import numpy as np
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
try:
    ax.plot(np.array([[1, 2], [3, 4]]))
    plt.show()
except ValueError as e:
    print("Expected ValueError:", e)