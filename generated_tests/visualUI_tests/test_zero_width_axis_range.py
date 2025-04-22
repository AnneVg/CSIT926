import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot([5, 5], [0, 1])
ax.set_xlim(5, 5)
fig.savefig("bva_03_zero_width_range.png")
plt.show()