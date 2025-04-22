import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.plot([-1e12, 1e12], [0, 1])
ax.set_xlim(-1e12, 1e12)
#fig.savefig("bva_01_large_axis_limits.png")
plt.show()