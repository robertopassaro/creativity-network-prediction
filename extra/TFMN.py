"""
TFMN visualization from a text string using EmoAtlas.

Input:  text (str)
Output: matplotlib figure (optionally saved to file)

Requirements:
    pip install emoatlas matplotlib
"""

import matplotlib.pyplot as plt
from emoatlas import EmoScores


def visualize_tfmn(
    text: str,
    language: str = "english",
    alpha_syntactic: float = 0.5,
    alpha_hypernyms: float = 0.0,
    alpha_synonyms: float = 0.0,
    thickness: float = 3.0,
    savepath: str | None = None,
    dpi: int = 300,
):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must be a non-empty string.")

    # Initialise EmoAtlas
    emo = EmoScores(language=language)

    # Build the textual forma mentis network
    fmn = emo.formamentis_network(text)

    # Draw network
    plt.figure(figsize=(12, 12))
    emo.draw_formamentis(
        fmn=fmn,
        alpha_syntactic=alpha_syntactic,
        alpha_hypernyms=alpha_hypernyms,
        alpha_synonyms=alpha_synonyms,
        thickness=thickness,
    )

    # Optional save
    if savepath is not None:
        plt.savefig(savepath, dpi=dpi, bbox_inches="tight", facecolor="white")

    plt.show()

    return fmn


if __name__ == "__main__":
    sample_text = (
        "There is a heavy gloom hanging over me today. The loan sharks are after me because I have a payment that is late. They exist to punish people like me, down own there luck. I might as well face the music and ask the boss for an extension on paying him back even though it will cost me more. I have learned one thing though, never bet on a rubber ducky race and use a bookie."
    )

    visualize_tfmn(sample_text, savepath="tfmn.png")
