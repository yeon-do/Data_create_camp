# Fashion Preference Prediction

**Predicting whether a person will like an outfit, from photos and survey answers.**

Team High Five (하이파이브) built this project for the university division of the 2024 Data Creator Camp, and presented it in both the preliminary and final rounds.

📄 **[Summary slides (PDF, Korean)](docs/fashion_preference_summary.pdf)** · [PowerPoint](docs/fashion_preference_summary.pptx)

> **Note:** Competition rules do not allow the data or the problems to be published, so this project is presented as a general data analysis workflow. All outfit pictures in the slides are our own drawings.
>
> 데이터 및 문제는 대회 규정상 공개가 불가하여, 전반적인 데이터 분석 흐름으로 재구성함.

## Results

| Task | Preliminary | Final |
|---|---|---|
| **Preference prediction (photo similarity)** | 84.09% | **84.83%** |
| Style classification (31 classes), all validation photos | 65.40% | 65.62% |
| Style classification, photos not in the training set | 22.75% | 22.51% |

The scores are from the competition runs; the code was reorganized afterwards. The validation set provided shares 529 of its 951 photos with the training set, so style accuracy is also given for the other 422.

### Training record

| Setting | Preliminary | Final |
|---|---|---|
| Optimizer | AdamW | SGD (momentum 0.9, weight decay 1e-4) |
| Batch size | 64 | 32 |
| Initial learning rate | 0.001 | 0.001 |
| Loss | Focal loss (α 0.8, γ 2.0) | Focal loss (α 0.8, γ 2.0) |
| Best epoch | – | 44 of 50 |

![Training and validation accuracy and loss over 50 epochs](results/training_curves.png)

Every epoch is in [`training_log.csv`](results/training_log.csv).

![Accuracy of each style](results/class_accuracy.png)

The numbers behind this chart are in [`class_accuracy.csv`](results/class_accuracy.csv).

## How it works

### 1. Classify the style

1. Remove the background with U2-Net, then crop the person with Mask R-CNN.
2. Resize to 224 × 224 with padding.
3. Add four augmented copies of the training set (4,070 → 20,350 photos).
4. Train ResNet-18 from random weights. Focal loss focuses on hard photos, to help with class imbalance: the largest class has 364 photos and the smallest has 31.

### 2. Compare photos

Collaborative filtering by style was not enough, because people liked some outfits and disliked others within the same style. We compared the photos themselves instead, using the cosine similarity of ResNet-18 features.

### 3. Predict the preference

For each photo, average its similarity to the three closest photos the person liked, and to the three closest they disliked. The thresholds are the midpoint between two clusters found with a Gaussian mixture model.

<img src="results/similarity_thresholds.png" width="560" alt="Two clusters of average similarity, with the two thresholds">

| Similarity to liked photos | Similarity to disliked photos | Prediction |
|---|---|---|
| ≥ 0.635 | < 0.64 | Like |
| < 0.635 | ≥ 0.64 | Dislike |
| Anything else | | Unclear → use the survey |

For unclear cases, a chi-square test finds the survey questions related to each person's preference. The person's earlier ratings are then averaged, with more weight on photos that got similar answers.

### 4. Recommend photos

Start from the six unrated photos most similar to those the person liked. Then pick the three whose survey answers best match the liked photos.

## Code

| File in `src/` | Role |
|---|---|
| `config.py` | Paths, constants, and settings for each round |
| `data_stats.py` | Count photos and valid survey labels by style |
| `preprocess.py` | Remove backgrounds, crop, and resize |
| `dataset.py` | Augmentation, data loaders, and duplicate removal |
| `model.py` | ResNet-18 and focal loss |
| `train.py` | Train and evaluate the style classifier |
| `image_similarity.py` | Extract features and compare photos |
| `survey.py` | Collect answers from the 100 most active respondents |
| `collaborative_filtering.py` | User-based and item-based filtering |
| `predict_preference.py` | Predict preferences and report accuracy |
| `recommend.py` | Recommend new photos to a respondent |

### Run

You need Python 3.10 or later, and a GPU is recommended for training.

```bash
pip install -r requirements.txt
cd src
export DATA_DIR=/path/to/data

python data_stats.py
python preprocess.py
python train.py
python image_similarity.py
python survey.py
python collaborative_filtering.py
python predict_preference.py
python recommend.py
```

Add `--preset preliminary` to `train.py` and `predict_preference.py` for the first-round settings, or `--images-only` to `predict_preference.py` to skip the survey step.

`DATA_DIR` must contain these folders:

```text
training_image/     # {W|T}_{image id}_{era}_{style}_{gender}.jpg
training_label/     # the same name + _{survey id}.json
validation_image/
validation_label/
```

## My role (Do-yeon Park)

This was a four-person team project.

**Lead on the style classification model and data preparation**

- **Image preprocessing (sole owner):** background removal with U2-Net, cropping with Mask R-CNN, resizing and padding, and augmentation.
- **ResNet-18 model:** trained the classifier and tuned hyperparameters, such as the optimizer and batch size, through experiments.
- **Label data:** removed labels that had no matching photo, and built the table of likes and dislikes for the 100 most active respondents.

**With the whole team:** for collaborative filtering and the survey step, we each shared ideas and ran experiments, then worked together on the direction we chose.

## Data and sharing

The data is not included. The competition provided it from [AI Hub](https://www.aihub.or.kr), whose [data policy](https://www.aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105) does not allow sharing it with others. AI Hub data is a project result of the Ministry of Science and ICT and the National Information Society Agency (NIA), Korea.

This repository has only our own code, a description of our methods, and overall results. It leaves out the original competition slides and problem sheets, dataset photos, and individual survey answers.
