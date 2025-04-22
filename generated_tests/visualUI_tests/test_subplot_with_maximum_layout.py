import matplotlib.pyplot as plt
fig, axs = plt.subplots(100, 1, figsize=(5, 200))
for i, ax in enumerate(axs):
    ax.plot([0, 1], [i, i + 1])
fig.savefig("bva_10_many_subplots.png")
plt.show()