import matplotlib.pyplot as plt

x = range(1, 11)
markers = ["o", "s", "^", "v", "D", "*", "+", "x"]

for i, marker in enumerate(markers):
    plt.plot(x, [i * 2] * 10, marker=marker, linestyle="")

plt.title("Different Matplotlib Markers")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.show()
