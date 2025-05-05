import matplotlib.pyplot as plt


# Function to add centered labels inside a box
def add_labels(x, y):
    for i in range(len(x)):
        plt.text(
            i, y[i] // 2, y[i], ha="center", bbox=dict(facecolor="white", alpha=0.5)
        )  # White box with slight transparency


x = ["Engineering", "BSc", "MBA", "Bcom", "BBA", "MSc"]
y = [9330, 4050, 3030, 5500, 8040, 4560]

# Setting figure size
plt.figure(figsize=(10, 5))

# Creating bar chart with red bars
plt.bar(x, y, color="blue")

# Adding value labels
add_labels(x, y)

# Adding title and labels
plt.title("College Admission")
plt.xlabel("Courses")
plt.ylabel("Number of Admissions")

plt.show()
