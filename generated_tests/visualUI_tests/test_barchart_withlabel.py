import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches # Removed unused import
import numpy as np
import pytest

@pytest.mark.mpl_image_compare
def test_barchart_withlabel():
    species = ('Adelie', 'Chinstrap', 'Gentoo')
    sex_counts = {
        'Male': np.array([55, 64, 22]),
        'Female': np.array([53, 44, 58]),
    }
    width = 0.6  # the width of the bars: can also be len(x) sequence


    fig, ax = plt.subplots()
    bottom = np.zeros(3)

    for sex, sex_count in sex_counts.items():
        p = ax.bar(species, sex_count, width, label=sex, bottom=bottom)
        bottom += sex_count

        ax.bar_label(p, label_type='center')

    ax.set_title('Number of penguins by sex')
    ax.legend()

    return fig