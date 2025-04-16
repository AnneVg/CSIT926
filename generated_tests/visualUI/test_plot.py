import matplotlib.pyplot as plt
import numpy as np
import pytest

# ✅ Step 3: Mark this test for image comparison
@pytest.mark.mpl_image_compare
def test_simple_plot():
    # ✅ Step 2: Generate a figure for testing
    x = np.linspace(0, 2 * np.pi, 100)
    y = np.sin(x)
    
    fig, ax = plt.subplots()
    ax.plot(x, y)
    ax.set_title("Sine Wave")

    return fig  # This figure will be visually tested
