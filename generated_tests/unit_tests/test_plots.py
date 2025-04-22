import matplotlib.pyplot as plt
import pytest

@pytest.mark.mpl_image_compare
def test_plot_regression():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [4, 5, 6])
    return fig
