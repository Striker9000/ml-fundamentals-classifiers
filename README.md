# ML Fundamentals: Classifiers

Seven small machine learning programs built with scikit-learn and pandas. They start with a six-row decision tree and work up through real datasets, label encoding, K-Nearest Neighbors, and hyperparameter tuning. Each program prints a short description and directions, trains a model, reports its accuracy, and most of them let you enter your own data for a prediction.

Weekly assignments for CSC373 Machine Learning, University of Advancing Technology, Spring 2026.

## What's inside

| Folder | Topic | Model | Data |
|---|---|---|---|
| `01_fighter_vs_bomber/` | First ML app: WWII radar classifies a plane from wingspan and fuselage length | Decision Tree | Six sample planes provided in course materials (inline) |
| `02_iris_classifier/` | Classifier on a scikit-learn toy dataset, with user input | Decision Tree | Iris (scikit-learn built-in) |
| `03_titanic_survival/` | pandas data cleaning plus a tkinter GUI | Decision Tree | `Titanic.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/c/titanic/data) |
| `04_ann_diagram/` | Script that draws a labeled generic neural network diagram | n/a | n/a |
| `05_mushroom_label_encoding/` | Turning text categories into numbers with `LabelEncoder` | Decision Tree | `mushrooms.csv`, 300 rows provided in course materials, columns modeled on the UCI Mushroom dataset |
| `06_heart_disease_knn/` | Feature scaling and KNN (K = 7) | KNN | `heart.csv`, 320 rows provided in course materials, columns follow the UCI Cleveland Heart Disease schema |
| `07_breast_cancer_tuning/` | Sweeping `max_depth` with test accuracy and 5-fold cross-validation | Decision Tree | `breast_cancer.csv`, Wisconsin Diagnostic Breast Cancer data (569 rows, 30 features, same layout as scikit-learn's `load_breast_cancer`) |

## How to run

```
pip install -r requirements.txt
cd 02_iris_classifier
python iris_classifier.py
```

Run each script from inside its own folder, since the CSVs sit next to the scripts. Most programs are interactive; type `q` at any prompt to quit. The Titanic app opens a tkinter window.

## Results

Numbers below are what the current code prints (held-out 20% test split, `random_state=42`):

| Program | Result |
|---|---|
| Iris | 100.0% test accuracy (30 test flowers) |
| Titanic | 81.0% test accuracy |
| Mushroom | 95.0% test accuracy |
| Heart disease KNN | 71.9% test accuracy |
| Breast cancer | 94.74% test accuracy, best `max_depth` = 3 (5-fold CV mean 0.932) |

The mushroom and heart datasets are small course datasets, so treat those scores as a demo, not a benchmark. None of these programs are medical or food safety tools.

## Author

Tyshaun Moore

## License

MIT. See `LICENSE`.
