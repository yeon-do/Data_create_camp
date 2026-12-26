"""User-based and item-based collaborative filtering on style scores.

A like counts +1 and a dislike -1, summed per respondent and style.
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from config import LIKE, RESPONSES_PATH
from data_stats import parse_name


def style_scores(responses):
    """Return a respondent x style table of summed likes (+1) and dislikes (-1)."""
    styles = ["_".join(parse_name(image)) for image in responses["image"]]
    scores = responses["Q5"].eq(LIKE) * 2 - 1
    return responses.assign(style=styles, score=scores).pivot_table(
        index="respondent", columns="style", values="score", aggfunc="sum", fill_value=0
    )


def similarity_table(table):
    """Return the cosine similarity between the rows of a table."""
    return pd.DataFrame(cosine_similarity(table), index=table.index, columns=table.index)


def user_based_score(scores, respondent, style, k=10):
    """Sum the scores that the k most similar respondents gave to a style."""
    similar = similarity_table(scores)[respondent].drop(respondent).nlargest(k).index
    return scores.loc[similar, style].sum()


def item_based_score(scores, respondent, style, k=5):
    """Sum the scores that the respondent gave to the k most similar styles."""
    similar = similarity_table(scores.T)[style].drop(style).nlargest(k).index
    return scores.loc[respondent, similar].sum()


def main():
    responses = pd.read_csv(RESPONSES_PATH)
    scores = style_scores(responses[responses["split"] == "train"])
    respondent, style = scores.index[0], scores.columns[0]
    print(f"Example style: {style} (above 0 = like, below 0 = dislike)")
    print("User-based score:", user_based_score(scores, respondent, style))
    print("Item-based score:", item_based_score(scores, respondent, style))


if __name__ == "__main__":
    main()
