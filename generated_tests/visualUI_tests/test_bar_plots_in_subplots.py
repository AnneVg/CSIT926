import matplotlib.pyplot as plt
import pandas as pd

# Create a DataFrame with random categorical data
data = {
    "Category": ["A", "B", "C", "D"],
    "Value1": np.random.randint(1, 10, 4),
    "Value2": np.random.randint(1, 10, 4),
    "Value3": np.random.randint(1, 10, 4),
}

df = pd.DataFrame(data)

# Create subplots with bar plots
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(12, 4))

df.plot(kind="bar", x="Category", y="Value1", color="skyblue", ax=axes[0])
df.plot(kind="bar", x="Category", y="Value2", color="lightgreen", ax=axes[1])
df.plot(kind="bar", x="Category", y="Value3", color="coral", ax=axes[2])

# Add titles
axes[0].set_title("Value1 Distribution")
axes[1].set_title("Value2 Distribution")
axes[2].set_title("Value3 Distribution")

# Adjust layout for better spacing
plt.tight_layout()

# Display the figure
plt.show()
