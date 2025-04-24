import matplotlib.pyplot as plt
import matplotlib.patches as mpatches # Import patches for proxy artists
import numpy as np
import pytest

@pytest.mark.mpl_image_compare
def test_barchart_individual_bar_color():
    fig, ax = plt.subplots()
    fruits = ['apple', 'blueberry', 'cherry', 'orange']
    counts = [70, 120, 30, 55]
    # bar_labels = ['red', 'blue', '_red', 'orange'] # No longer needed for the bar call
    bar_colors = ['tab:red', 'tab:blue', 'tab:red', 'tab:orange']

    # Remove label=bar_labels from here
    ax.bar(fruits, counts, color=bar_colors)

    ax.set_ylabel('fruit supply')
    ax.set_title('Fruit supply by kind and color')

    # Create proxy artists for legend
    unique_colors = {'tab:red': 'red', 'tab:blue': 'blue', 'tab:orange': 'orange'}
    patches = [mpatches.Patch(color=color, label=label) for color, label in unique_colors.items()]
    ax.legend(handles=patches, title='Fruit color') # Use handles for proxy artists

    return fig