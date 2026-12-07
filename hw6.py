
# https://github.com/ilyassst0777/ista131-hw6

"""
Name: Ilyas Tungyshbayev
Section Leader: Tingting Thompson
Date: November 23, 2026
ISTA 131 Hw6
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob


def get_sentiment(filename):
    """Calculate mean polarity and sample standard deviation."""
    with open(filename, "r", encoding="utf-8") as file:
        tweets = json.load(file)

    sentiments = []

    for tweet in tweets:
        sentiment = TextBlob(tweet).sentiment

        if sentiment.polarity == 0.0 and sentiment.subjectivity == 0.0:
            continue

        sentiments.append(sentiment.polarity)

    mean = np.mean(sentiments)
    sample_sd = np.std(sentiments, ddof=1)

    return [mean, sample_sd]


def get_ct_sentiment_frame():
    """Create the sentiment DataFrame for Trump and Biden."""

    trump_1005 = get_sentiment("data/trump_231005_730am.json")
    trump_1006 = get_sentiment("data/trump_231006_330pm.json")

    biden_1005 = get_sentiment("data/biden_231005_730am.json")
    biden_1006 = get_sentiment("data/biden_231006_330pm.json")

    data = {
        "10/5 mean": [trump_1005[0], biden_1005[0]],
        "10/5 std": [trump_1005[1], biden_1005[1]],
        "10/6 mean": [trump_1006[0], biden_1006[0]],
        "10/6 std": [trump_1006[1], biden_1006[1]]
    }

    return pd.DataFrame(data, index=["Trump", "Biden"])


def make_fig(frame):
    """Create and return the sentiment bar chart."""

    fig, ax = plt.subplots(figsize=(10, 7))

    means = frame[["10/5 mean", "10/6 mean"]]
    errors = frame[["10/5 std", "10/6 std"]]

    means.T.plot(
        kind="bar",
        ax=ax,
        yerr=errors.T,
        capsize=8,
        color=["#2878B5", "#E07A36"],
        width=0.7
    )

    ax.set_title(
        "Tweet Sentiment: Trump vs Biden",
        fontsize=22,
        fontweight="bold",
        pad=20
    )

    ax.set_ylabel("Mean Sentiment Polarity", fontsize=16)
    ax.set_xlabel("Date", fontsize=16)

    ax.set_xticklabels(
        ["October 5, 2023", "October 6, 2023"],
        rotation=0,
        fontsize=14
    )

    ax.tick_params(axis="y", labelsize=13)
    ax.legend(
        title="Candidate",
        fontsize=13,
        title_fontsize=14
    )

    ax.axhline(y=0, color="gray", linewidth=1, linestyle="--")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)

    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F7F8FA")

    for spine in ax.spines.values():
        spine.set_color("#444444")

    fig.tight_layout()

    return fig


def main():
    """Run sentiment analysis and display the chart."""

    frame = get_ct_sentiment_frame()

    print(frame)

    fig = make_fig(frame)
    plt.show()

    return fig


if __name__ == "__main__":
    main()
