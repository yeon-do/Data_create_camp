"""Predict whether a respondent likes an image.

1. Image similarity: compare the image with those the respondent already liked and disliked.
2. Survey answers: decide the unclear cases with the respondent's other survey answers.
"""

import argparse
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.mixture import GaussianMixture

from config import DISLIKE, LIKE, PRESETS, RESPONSES_PATH, SIMILARITY_PATH

SINGLE_SIDE_THRESHOLD = 0.4  # for respondents who only liked, or only disliked, images
SIGNIFICANCE = 0.05
NUM_FALLBACK_QUESTIONS = 5
SURVEY_THRESHOLD = 1.454  # answers are 1 (dislike) or 2 (like)


def top_mean(similarity, image, others, k):
    """Average similarity between an image and its k most similar images in a group."""
    others = [other for other in others if other in similarity.index]
    if image not in similarity.index or not others:
        return 0.0
    return similarity.loc[image, others].nlargest(k).mean()


def find_thresholds(train, similarity, preset, exclude_self=False):
    """Fit two Gaussian clusters to the training answers and return the midpoint of their centers.

    Set exclude_self=True to leave out the comparison of each image with itself.
    """
    points = []
    for _, answers in train.groupby("respondent"):
        liked = answers.loc[answers["Q5"] == LIKE, "image"].tolist()
        disliked = answers.loc[answers["Q5"] == DISLIKE, "image"].tolist()
        for image in liked + disliked:
            skip = {image} if exclude_self else set()
            points.append(
                (
                    top_mean(similarity, image, [i for i in liked if i not in skip], preset.top_like),
                    top_mean(similarity, image, [i for i in disliked if i not in skip], preset.top_dislike),
                )
            )
    return GaussianMixture(n_components=2, random_state=42).fit(points).means_.mean(axis=0)


def predict_by_image(like_mean, dislike_mean, preset):
    """Return (prediction, case). The case is "unclear" when no threshold rule applies."""
    if like_mean == 0:
        return (LIKE if dislike_mean < SINGLE_SIDE_THRESHOLD else DISLIKE), "one_sided"
    if dislike_mean == 0:
        return (LIKE if like_mean > SINGLE_SIDE_THRESHOLD else DISLIKE), "one_sided"
    if like_mean >= preset.like_threshold and dislike_mean < preset.dislike_threshold:
        return LIKE, "clear_like"
    if dislike_mean >= preset.dislike_threshold and like_mean < preset.like_threshold:
        return DISLIKE, "clear_dislike"
    return (LIKE if like_mean > dislike_mean else DISLIKE), "unclear"


def select_questions(train):
    """Find the questions related to each respondent's preference with a chi-square test.

    Respondents without any related question get the most common ones.
    """
    questions = [c for c in train.columns if c.startswith("Q") and c != "Q5"]
    selected = {}
    for respondent, answers in train.groupby("respondent"):
        selected[respondent] = [
            question
            for question in questions
            if answers[question].nunique() > 1
            and answers["Q5"].nunique() > 1
            and chi2_contingency(pd.crosstab(answers[question], answers["Q5"])).pvalue < SIGNIFICANCE
        ]
    counts = Counter(question for chosen in selected.values() for question in chosen)
    fallback = [question for question, _ in counts.most_common(NUM_FALLBACK_QUESTIONS)]
    return {respondent: chosen or fallback for respondent, chosen in selected.items()}


def predict_by_survey(answer, known, questions):
    """Average the known preferences, weighted by how similar the survey answers are."""
    if not questions or known.empty:
        return None
    known_values = np.nan_to_num(known[questions].to_numpy(dtype=float))
    values = np.nan_to_num(answer[questions].to_numpy(dtype=float))
    weights = 1 / (1 + np.linalg.norm(known_values - values, axis=1))
    score = np.average(known["Q5"], weights=weights)
    return LIKE if score >= SURVEY_THRESHOLD else DISLIKE


def predict(responses, similarity, preset, use_survey=True):
    """Predict every validation answer from the respondent's training answers."""
    train = responses[responses["split"] == "train"]
    val = responses[responses["split"] == "val"]
    questions = select_questions(train) if use_survey else {}
    results = []

    for respondent, answers in val.groupby("respondent"):
        known = train[train["respondent"] == respondent].drop_duplicates("image")
        liked = known.loc[known["Q5"] == LIKE, "image"]
        disliked = known.loc[known["Q5"] == DISLIKE, "image"]
        for _, answer in answers.iterrows():
            prediction, case = predict_by_image(
                top_mean(similarity, answer["image"], liked, preset.top_like),
                top_mean(similarity, answer["image"], disliked, preset.top_dislike),
                preset,
            )
            if use_survey and case == "unclear":
                prediction = predict_by_survey(answer, known, questions.get(respondent)) or prediction
            results.append(
                {
                    "case": case,
                    "correct": prediction == answer["Q5"],
                    # The same respondent already rated this image in the training data
                    "seen": answer["image"] in set(known["image"]),
                }
            )
    return pd.DataFrame(results)


def report(results):
    print(f"Accuracy: {results['correct'].mean():.2%} of {len(results)} answers")
    print(results.groupby("case")["correct"].agg(["count", "mean"]))
    unseen = results[~results["seen"]]
    if len(unseen):
        print(f"Accuracy on images not rated in training: {unseen['correct'].mean():.2%} of {len(unseen)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--preset", choices=PRESETS, default="final")
    parser.add_argument("--images-only", action="store_true", help="skip the survey step")
    args = parser.parse_args()

    responses = pd.read_csv(RESPONSES_PATH)
    similarity = pd.read_pickle(SIMILARITY_PATH)
    preset = PRESETS[args.preset]

    thresholds = find_thresholds(responses[responses["split"] == "train"], similarity, preset)
    print("Thresholds fitted to this data (like, dislike):", thresholds.round(3))
    print("Thresholds in use:", preset.like_threshold, preset.dislike_threshold)
    report(predict(responses, similarity, preset, use_survey=not args.images_only))


if __name__ == "__main__":
    main()
