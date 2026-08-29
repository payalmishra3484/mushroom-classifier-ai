# 🍄 Mushroom Classifier — Complete AI/ML + Streamlit Project

A college-ready machine-learning project that predicts whether a mushroom is **Edible (e)** or **Poisonous (p)** from its physical characteristics.

## Why this version is deployment-friendly

- No `.venv` folder is included.
- The Streamlit entry point is simply `app.py` in the project root.
- Preprocessing and the Random Forest model are kept together in one scikit-learn Pipeline.
- `OneHotEncoder(handle_unknown="ignore")` prevents common category/encoding errors.
- The app has a fallback: if the saved model cannot be loaded, it retrains automatically from the included CSV.
- `requirements.txt` is kept small.
- `runtime.txt` specifies Python 3.11.

## Project structure

```text
mushroom-classifier-ai/
├── app.py
├── train_model.py
├── requirements.txt
├── runtime.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   └── mushrooms.csv
├── model/
│   ├── mushroom_pipeline.joblib
│   └── metrics.json
└── notebooks/
    └── mushroom_classification.ipynb
```

## Dataset

The included CSV is the classic UCI Mushroom dataset. It contains 8,124 records and 22 categorical input features plus the target `class`.

Target:
- `e` = edible
- `p` = poisonous

This is an educational dataset and the application must **not** be used for real-world mushroom safety decisions.

## Run in VS Code / Windows

Open the project folder in VS Code, then run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the local Streamlit URL shown in the terminal (normally `http://localhost:8501`).

## Run from GitHub + Streamlit Community Cloud

1. Create a new GitHub repository.
2. Upload **all files inside this project folder** to the repository root.
3. Make sure `app.py`, `requirements.txt`, `runtime.txt`, `data/`, and `model/` are visible at the repository root level.
4. Open Streamlit Community Cloud and choose **Create app / New app**.
5. Select your GitHub repository and branch.
6. Set the main file path to:

```text
app.py
```

7. Deploy.

The cloud service installs the packages from `requirements.txt` and starts `app.py`.

## Model methodology

The project uses:

- Train/test split: 80/20
- Stratification: enabled
- Preprocessing: One-Hot Encoding
- Classifier: Random Forest
- Trees: 250
- Random state: 42
- Class weighting: balanced

The complete preprocessing + model pipeline is saved as `model/mushroom_pipeline.joblib`.

## Viva explanation in one minute

> "My project is a mushroom classification system based on machine learning. The input dataset contains mushroom physical characteristics such as cap shape, odor, gill size, ring type, population and habitat. The target variable has two classes: edible and poisonous. I first separate the features and target, then use one-hot encoding because the input features are categorical. I train a Random Forest classifier on 80% of the data and evaluate it on the remaining 20% using accuracy, precision, recall, F1-score and a confusion matrix. Finally, I integrate the trained pipeline into Streamlit, where the user selects mushroom characteristics and gets a predicted class with model confidence. The project is deployed through GitHub and Streamlit Community Cloud."

## Important viva questions

### 1. What is the objective?
To classify a mushroom as edible or poisonous from its categorical physical characteristics.

### 2. Why Random Forest?
It combines many decision trees, handles nonlinear relationships well, works well with categorical features after encoding, and is robust for this dataset.

### 3. Why One-Hot Encoding?
The feature values are categories, not numerical measurements. One-hot encoding converts categories into machine-readable binary columns without imposing an artificial numeric order.

### 4. What is train-test split?
It separates data used for learning from unseen data used for evaluation. Here it is 80% training and 20% testing.

### 5. What is overfitting?
Overfitting happens when a model learns the training data too closely and performs poorly on unseen data.

### 6. What is accuracy?
Accuracy is the fraction of all predictions that are correct.

### 7. What is precision?
Precision tells us, among samples predicted as a class, how many actually belong to that class.

### 8. What is recall?
Recall tells us, among samples that truly belong to a class, how many the model correctly identifies.

### 9. What is F1-score?
F1-score is the harmonic mean of precision and recall.

### 10. Why Streamlit?
Streamlit quickly converts a Python ML model into an interactive web application without requiring a separate frontend framework.

### 11. Why GitHub?
GitHub stores the source code and project files and makes the repository easy to connect to Streamlit Community Cloud for deployment.

### 12. What happens when the user clicks Predict?
Streamlit collects the selected categorical values, creates a one-row DataFrame, sends it through the same preprocessing and Random Forest pipeline, and displays the predicted class and probability.

### 13. What is `handle_unknown="ignore"`?
It prevents prediction from failing if a category appears at inference time that was not present during training.

### 14. Why save a Pipeline instead of separate encoders?
A Pipeline keeps preprocessing and prediction together, reducing the risk of training/inference mismatch.

### 15. Is the application safe for eating wild mushrooms?
No. It is only an educational ML demonstration and should never be used as the sole basis for identifying edible mushrooms.
