"""Recommend new photos to a respondent.

1. Find photos similar to those the respondent liked.
2. Rank them by how closely their survey answers match the answers for the liked photos.
"""

import argparse

import numpy as np
import pandas as pd

from config import LIKE, RESPONSES_PATH, SIMILARITY_PATH
from predict_preference import select_questions


def similar_photos(similarity, liked, rated, n):
    """Return the n unrated photos closest to any liked photo."""
    liked = [image for image in liked if image in similarity.index]
    return similarity.loc[liked].drop(columns=rated, errors="ignore").max().nlargest(n)


def recommend(responses, similarity, respondent, candidates=6, n=3):
    train = responses[responses["split"] == "train"]
    own = train[train["respondent"] == respondent]
    liked = own.loc[own["Q5"] == LIKE, "image"].unique()
    photos = similar_photos(similarity, liked, own["image"].unique(), candidates)

    # Describe each photo by its average answers from all respondents
    questions = select_questions(train)[respondent]
    answers = train.groupby("image")[questions].mean().fillna(0)
    liked_answers = answers.loc[liked].to_numpy()

    def survey_match(image):
        if image not in answers.index:
            return 0.0
        distances = np.linalg.norm(liked_answers - answers.loc[image].to_numpy(), axis=1)
        return (1 / (1 + distances)).mean()

    matches = [survey_match(image) for image in photos.index]
    result = pd.DataFrame({"photo_similarity": photos, "survey_match": matches})
    return result.sort_values(["survey_match", "photo_similarity"], ascending=False).head(n)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--respondent", type=int, help="respondent id (default: the first one)")
    args = parser.parse_args()

    responses = pd.read_csv(RESPONSES_PATH)
    similarity = pd.read_pickle(SIMILARITY_PATH)
    respondent = args.respondent or responses["respondent"].iloc[0]
    print(recommend(responses, similarity, respondent))


if __name__ == "__main__":
    main()
