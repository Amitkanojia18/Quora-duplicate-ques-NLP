# Quora Duplicate Question Pair Detection

A Natural Language Processing (NLP) project to identify whether two Quora questions are duplicates or semantically equivalent.

The project explores **Exploratory Data Analysis (EDA), text preprocessing, feature engineering, Bag of Words (BoW), similarity-based features, dimensionality reduction, and machine learning classification** to detect duplicate question pairs.

---

## Project Overview

Duplicate questions are a common problem in question-answering platforms such as Quora. The same question can be asked multiple times using different wording.

For example:

> **Question 1:** How can I improve my drawing?

> **Question 2:** How can I improve my drawing skills?

These questions may have the same intent even though their wording is different.

The objective of this project is to build a machine learning pipeline that predicts whether a pair of questions is:

* `0` → Not Duplicate
* `1` → Duplicate

---

## Dataset

The project uses the **Quora Question Pairs** dataset.

The dataset contains pairs of questions along with a target variable indicating whether the questions are duplicates.

### Dataset Columns

| Column         | Description                             |
| -------------- | --------------------------------------- |
| `id`           | Unique identifier for the question pair |
| `qid1`         | ID of the first question                |
| `qid2`         | ID of the second question               |
| `question1`    | First question                          |
| `question2`    | Second question                         |
| `is_duplicate` | Target variable                         |

The dataset contains approximately **404K question pairs**.

For feature engineering and model development, a reproducible sample of **30,000 question pairs** is used with `random_state=2`.

---

# Project Workflow

```text
Quora Question Pair Dataset
            │
            ▼
    Exploratory Data Analysis
            │
            ▼
     Data Sampling
       (30,000 rows)
            │
            ▼
    Text Preprocessing
            │
            ▼
    Basic Feature Engineering
            │
            ▼
   Advanced Feature Engineering
            │
            ├───────────────┐
            ▼               ▼
      Similarity         Bag of Words
       Features          (6,000 features)
            │               │
            └───────┬───────┘
                    ▼
            Final Feature Matrix
                    │
                    ▼
            Train / Test Split
                 (80 / 20)
                    │
                    ▼
        ┌───────────────────────┐
        │                       │
        ▼                       ▼
 Random Forest              XGBoost
        │                       │
        └───────────┬───────────┘
                    ▼
              Evaluation
                    │
                    ▼
        Duplicate / Non-Duplicate
               Prediction
```

---

# 1. Exploratory Data Analysis

The `Eda.ipynb` notebook performs the initial analysis of the dataset.

The analysis includes:

* Checking missing values
* Checking duplicate rows
* Understanding the target distribution
* Analysing duplicate vs non-duplicate question pairs
* Studying the number of unique questions
* Visualizing the class distribution

For the 30,000-row working sample:

| Class               |  Count | Percentage |
| ------------------- | -----: | ---------: |
| Non-Duplicate (`0`) | 19,013 |     63.38% |
| Duplicate (`1`)     | 10,987 |     36.62% |

The sample contains:

* **55,299 unique questions**
* **3,480 questions appearing repeatedly**

---

# 2. Text Preprocessing

The project applies custom preprocessing to both questions.

The preprocessing pipeline includes:

### Lowercasing

All text is converted to lowercase.

### Special Character Handling

Special symbols are converted into textual representations.

Examples:

```text
%  → percent
$  → dollar
₹  → rupee
€  → euro
@  → at
```

### Number Normalization

Large numerical values are represented using shorter textual forms.

Examples:

```text
1000       → 1k
1000000    → 1m
1000000000 → 1b
```

### Contraction Expansion

Common English contractions are expanded.

Examples:

```text
can't  → can not
don't  → do not
I'm    → I am
you're → you are
isn't  → is not
```

### HTML Removal

HTML tags are removed using BeautifulSoup.

### Punctuation Removal

Punctuation and non-word characters are removed using regular expressions.

---

# 3. Feature Engineering

The project develops a set of handcrafted features to capture lexical, token-level, length-based and fuzzy similarity between two questions.

Before BoW expansion, the processed dataset contains **23 columns**, consisting of:

* `1` target column: `is_duplicate`
* `22` engineered features

---

## Basic Features

### 1. Question Length

```text
q1_len
q2_len
```

Number of characters in each question.

### 2. Number of Words

```text
q1_num_words
q2_num_words
```

Number of words in each question.

### 3. Common Words

```text
word_common
```

Number of words common to both questions.

### 4. Total Unique Words

```text
word_total
```

Total number of unique words across the two questions.

### 5. Word Share

```text
word_share
```

Ratio of common words to total words.

---

# 4. Advanced Token Features

The project introduces eight token-level similarity features.

| Feature         | Description                                           |
| --------------- | ----------------------------------------------------- |
| `cwc_min`       | Common non-stopwords relative to the smaller question |
| `cwc_max`       | Common non-stopwords relative to the larger question  |
| `csc_min`       | Common stopwords relative to the smaller stopword set |
| `csc_max`       | Common stopwords relative to the larger stopword set  |
| `ctc_min`       | Common tokens relative to the smaller question        |
| `ctc_max`       | Common tokens relative to the larger question         |
| `last_word_eq`  | Whether both questions have the same last word        |
| `first_word_eq` | Whether both questions have the same first word       |

These features help capture whether two questions share important words and tokens.

---

# 5. Length-Based Features

Three additional features are generated:

### `abs_len_diff`

Absolute difference between the number of words in the two questions.

### `mean_len`

Average number of words in the two questions.

### `longest_substr_ratio`

Ratio based on the longest common substring between the two questions.

---

# 6. Fuzzy Similarity Features

Fuzzy string matching is used to capture similarity even when the exact wording is different.

The project uses `fuzzywuzzy`.

Four fuzzy features are generated:

| Feature              | Description                     |
| -------------------- | ------------------------------- |
| `fuzz_ratio`         | Overall fuzzy similarity        |
| `fuzz_partial_ratio` | Partial string similarity       |
| `token_sort_ratio`   | Similarity after sorting tokens |
| `token_set_ratio`    | Similarity based on token sets  |

These features are particularly useful when two questions contain similar words in different orders.

---

# 7. Feature Analysis

The project analyses the engineered features using visualizations such as:

* Distribution plots
* Pair plots
* Feature comparisons for duplicate and non-duplicate questions
* Correlation-style visual analysis
* t-SNE visualization

The 15 advanced similarity features are scaled using `MinMaxScaler` before applying t-SNE.

---

# 8. Bag of Words

After generating the handcrafted features, **Bag of Words (BoW)** is used to convert the questions into numerical representations.

`CountVectorizer` is configured with:

```python
max_features=3000
```

A separate 3,000-dimensional representation is generated for:

* `question1`
* `question2`

Therefore:

```text
Question 1 → 3,000 BoW features
Question 2 → 3,000 BoW features
```

Total:

```text
6,000 BoW features
```

These are combined with the engineered features.

The resulting dataset contains:

```text
30,000 rows × 6,023 columns
```

This consists of:

```text
1 target column
22 engineered features
6,000 BoW features
-------------------
6,023 total columns
```

---

# 9. Machine Learning Models

Two classification algorithms are explored.

## Random Forest

A `RandomForestClassifier` is trained using the combined feature representation.

## XGBoost

An `XGBClassifier` is also trained to compare its performance with Random Forest.

The data is divided using:

```python
train_test_split(
    test_size=0.2,
    random_state=1
)
```

Therefore:

```text
80% → Training
20% → Testing
```

---

# 10. Model Performance

The project compares a basic BoW-only approach with the enhanced feature-engineering approach.

### BoW-Only Baseline

| Model         |   Accuracy |
| ------------- | ---------: |
| Random Forest | **73.95%** |
| XGBoost       | **73.48%** |

### BoW + Engineered Features

| Model         |   Accuracy |
| ------------- | ---------: |
| Random Forest | **78.27%** |
| XGBoost       | **78.63%** |

The engineered similarity and linguistic features improve the classification performance compared with using BoW features alone.

### Best Result

The best observed accuracy in this implementation is:

**XGBoost — 78.63%**

---

# 11. Confusion Matrix

The enhanced models are also evaluated using confusion matrices.

### Random Forest

```text
[[3223,  589],
 [ 715, 1473]]
```

### XGBoost

```text
[[3161,  651],
 [ 631, 1557]]
```

These matrices provide a more detailed view of:

* True Negatives
* False Positives
* False Negatives
* True Positives

---

# 12. Model and Vectorizer Serialization

The final Random Forest model and CountVectorizer are serialized using Python's `pickle` module.

```python
pickle.dump(rf, open('model.pkl', 'wb'))
pickle.dump(cv, open('cv.pkl', 'wb'))
```

These files can be used later to load the trained model and vectorizer without retraining them.

---

# Repository Structure

```text
NLP_ques_pair_project/
│
├── train.csv
│
├── Eda.ipynb
│
├── BoW_preprocess_adv_features.ipynb
│
├── BoW_New_features.ipynb
│
├── Only_Bow.ipynb
│
├── model.pkl
│
├── cv.pkl
│
└── README.md
```

> `model.pkl` and `cv.pkl` are generated after running the final model-training section. If you do not plan to upload the trained model files, they can be excluded from the repository and added to `.gitignore`.

---

# Notebook Description

### `Eda.ipynb`

Performs exploratory data analysis on the Quora question-pair dataset.

Includes:

* Missing-value analysis
* Duplicate analysis
* Class distribution
* Unique question analysis
* Basic visualizations

### `BoW_New_features.ipynb`

Explores the dataset and develops the initial handcrafted features.

Includes:

* Basic feature engineering
* Feature analysis
* Bag of Words representation
* Model experiments

### `BoW_preprocess_adv_features.ipynb`

Contains the main feature-engineering and modeling pipeline.

Includes:

* Text preprocessing
* Basic features
* Advanced token features
* Length-based features
* Fuzzy similarity features
* t-SNE visualization
* Bag of Words
* Random Forest
* XGBoost
* Confusion matrices
* Model serialization

### `Only_Bow.ipynb`

Provides a baseline experiment using only Bag of Words features.

This allows comparison between:

```text
BoW Only
vs.
BoW + Engineered Features
```

---

# Technologies Used

* Python
* Jupyter Notebook
* Pandas
* NumPy
* Matplotlib
* Seaborn
* NLTK
* BeautifulSoup
* Regular Expressions
* Scikit-learn
* FuzzyWuzzy
* Distance
* XGBoost
* Pickle

---

# Key Learning Outcomes

Through this project, the following NLP and machine learning concepts were implemented:

* Exploratory Data Analysis
* Text preprocessing
* Contraction handling
* HTML and punctuation removal
* Tokenization
* Stopword-based feature extraction
* Lexical similarity
* Fuzzy string matching
* Length-based feature engineering
* Bag of Words
* Feature scaling
* t-SNE dimensionality reduction
* Random Forest classification
* XGBoost classification
* Confusion matrix analysis
* Model serialization

---

# Conclusion

This project demonstrates that handcrafted linguistic and similarity-based features can provide valuable information beyond traditional Bag of Words representations.

The BoW-only baseline achieved approximately **74% accuracy**, while combining BoW with engineered question-pair features increased the observed performance to approximately **78.63% with XGBoost**.

The project therefore demonstrates a complete NLP classification workflow, from raw question-pair data and preprocessing to feature engineering, vectorization, model training and evaluation.
