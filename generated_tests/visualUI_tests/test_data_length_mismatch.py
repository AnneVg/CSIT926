import matplotlib.pyplot as plt
fig, ax = plt.subplots()
try:
    ax.plot([1, 2], [1])
    plt.show()
except ValueError as e:
    print("Expected ValueError:", e)