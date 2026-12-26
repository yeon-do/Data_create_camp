"""Collect the survey answers of the most active respondents."""

import json

import pandas as pd

from config import IMAGE_DIRS, LABEL_DIRS, LIKE, RESPONSES_PATH
from data_stats import find_valid_labels

NUM_RESPONDENTS = 100
SCALE_QUESTIONS = {"Q411", "Q412", "Q413", "Q414"}  # the other Q4 answers become 0 or 1


def load_responses(split):
    """Return one row per answer: respondent, image, split, and every survey question."""
    rows = []
    for path in find_valid_labels(LABEL_DIRS[split], IMAGE_DIRS[split]):
        label = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "respondent": label["user"]["R_id"],
                "image": label["imgName"].removesuffix(".jpg"),
                "split": split,
                **label["item"]["survey"],
            }
        )
    responses = pd.DataFrame(rows)
    for column in responses.columns:
        if column.startswith("Q4") and column not in SCALE_QUESTIONS:
            responses[column] = (responses[column] > 0).astype(int)
    return responses


def keep_top_respondents(responses, n=NUM_RESPONDENTS):
    top = responses["respondent"].value_counts().head(n).index
    return responses[responses["respondent"].isin(top)].reset_index(drop=True)


def summarize(responses):
    """Count liked and disliked images per respondent and split."""
    answer = responses["Q5"].eq(LIKE).map({True: "like", False: "dislike"})
    return pd.crosstab(responses["respondent"], [responses["split"], answer])


def main():
    responses = pd.concat([load_responses("train"), load_responses("val")], ignore_index=True)
    responses = keep_top_respondents(responses)
    RESPONSES_PATH.parent.mkdir(parents=True, exist_ok=True)
    responses.to_csv(RESPONSES_PATH, index=False)
    print(summarize(responses).describe())


if __name__ == "__main__":
    main()
