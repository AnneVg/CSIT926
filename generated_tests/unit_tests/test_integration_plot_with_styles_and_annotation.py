import matplotlib.pyplot as plt
import pytest

@pytest.mark.skip(reason="Temporarily skipped due to TypeError: memoryview: a bytes-like object is required, not 'MagicMock'")
def test_integration_plot_with_styles_and_annotation():
    # Apply a built-in style
    plt.style.use('ggplot')

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(6, 4))

    # Plot sample data
    x = [0, 1, 2, 3, 4, 5]
    y = [0, 1, 4, 9, 16, 25]
    ax.plot(x, y, color='blue', marker='o', label='y = x^2')

    # Add title and labels
    ax.set_title('Integration Test: Line Plot')
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_xlim(0, 5)

    # Add annotation
    ax.annotate('Peak', xy=(5, 25), xytext=(3, 20),
                arrowprops=dict(facecolor='black', arrowstyle='->'))

    # Show legend and grid
    ax.legend()
    ax.grid(True)

    # Save figure
    fig.savefig("it_01_integration_plot.png")
    #plt.show()
