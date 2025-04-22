import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.plot([-1e-12, 1e-12], [0, 1])
ax.set_xlim(-1e-12, 1e-12)
#fig.savefig("./generated/visualUI/baseline_images/bva_02_small_axis_limits.png")
plt.show()