"""
CSC373 Week 7 - K-Nearest Neighbors
Heart Disease Risk Classifier (KNN)

Dataset: heart.csv (320 rows x 10 cols) - schema modeled on the UCI
Cleveland Heart Disease dataset (Kaggle: ronitf/heart-disease-uci).
Target = 1 if the patient has heart disease, 0 if not.

Run:  python heart_knn.py
"""

# pandas to load the CSV
import pandas as pd
# KNN classifier
from sklearn.neighbors import KNeighborsClassifier
# StandardScaler is important for KNN because distance is scale-sensitive
from sklearn.preprocessing import StandardScaler
# train/test split for an honest accuracy score
from sklearn.model_selection import train_test_split
# accuracy_score to report model performance
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------------------------
# SECTION 1 - Print description + directions for a first-time user
# ---------------------------------------------------------------------------

# top banner
print("=" * 70)
# program title
print("   HEART DISEASE RISK CLASSIFIER")
# close the banner
print("=" * 70)
# blank line for breathing room
print()
# paragraph describing what the program is
print("This program is a machine learning app that uses the K-Nearest")
# second sentence
print("Neighbors (KNN) algorithm to estimate whether a patient is likely")
# third sentence
print("to have heart disease. Given a patient's vitals, KNN finds the K")
# fourth sentence
print("closest patients in the training data and predicts the majority")
# fifth sentence
print("label among those neighbors. We use K = 7.")
# blank line between paragraph and directions
print()
# directions header
print("HOW TO USE:")
# direction 1
print("  1. The program loads heart.csv, scales the features, and trains.")
# direction 2
print("  2. You will see the accuracy score on held-out test data.")
# direction 3
print("  3. Then answer nine quick questions about a patient's vitals.")
# direction 4
print("  4. The program predicts HEART DISEASE or NO HEART DISEASE")
# direction 5
print("     and shows how confident KNN was.")
# direction 6 safety note
print("  NOTE: This is a classroom demo - do NOT use for real diagnosis.")
# blank line before the work starts
print()


# ---------------------------------------------------------------------------
# SECTION 2 - Load the dataset with pandas
# ---------------------------------------------------------------------------

# read the CSV into a DataFrame
df = pd.read_csv("heart.csv")
# show row/column counts
print(f"Loaded heart.csv:  {df.shape[0]} rows  x  {df.shape[1]} columns")
# show the first five rows so the user sees the raw data
print("\nFirst 5 patients in the dataset:")
print(df.head().to_string(index=False))
# blank line before scaling
print()


# ---------------------------------------------------------------------------
# SECTION 3 - Pick features and target, split, scale, and train
# KNN is distance-based, so scaling features to similar ranges matters a lot
# ---------------------------------------------------------------------------

# everything except 'target' is a feature
feature_columns = [c for c in df.columns if c != "target"]
# human-friendly labels for the input prompts so the user knows what to type
feature_prompts = {
    "age": "Age in years (29-77): ",
    "sex": "Sex (0 = female, 1 = male): ",
    "cp": "Chest pain type (0-3; 0 = typical, 3 = asymptomatic): ",
    "trestbps": "Resting blood pressure in mmHg: ",
    "chol": "Serum cholesterol in mg/dL: ",
    "fbs": "Fasting blood sugar > 120 mg/dL (0 = no, 1 = yes): ",
    "thalach": "Max heart rate achieved on treadmill: ",
    "exang": "Exercise-induced angina (0 = no, 1 = yes): ",
    "oldpeak": "ST depression after exercise (e.g. 1.2): ",
}

# build the feature matrix and the target vector
X = df[feature_columns]
# target is the binary disease flag
y = df["target"]

# hold out 20 percent for a fair accuracy score
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# fit the scaler on the training data so the transform is learned fairly
scaler = StandardScaler().fit(X_train)
# transform train and test with the same scaler so distances are consistent
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# create the KNN model; K = 7 is a common default for datasets this size
knn_model = KNeighborsClassifier(n_neighbors=7)
# fit the KNN on the scaled training data
knn_model.fit(X_train_scaled, y_train)
# predict on the held-out scaled test data
test_predictions = knn_model.predict(X_test_scaled)
# compute held-out accuracy
model_accuracy = accuracy_score(y_test, test_predictions)

# big visible accuracy header so it is easy to find
print("=" * 70)
print(f"   KNN ACCURACY ON HELD-OUT TEST SET:  {model_accuracy * 100:.1f}%")
# flag whether the model clears a 70 percent accuracy target
if model_accuracy > 0.70:
    print("   Above the 70% accuracy target.")
else:
    print("   Accuracy is below 70%. Consider tuning n_neighbors.")
print("=" * 70)
print()


# ---------------------------------------------------------------------------
# SECTION 4 - Let the user enter their own patient profile
# ---------------------------------------------------------------------------

# small helper that asks for a number and keeps asking until the answer is valid
def ask_number(prompt_text):
    # infinite loop until we return a float or the quit sentinel
    while True:
        # read the user's raw answer
        raw_value = input(prompt_text)
        # honor the quit option
        if raw_value.strip().lower() == "q":
            return "q"
        # try to cast to float so either ints or decimals work
        try:
            return float(raw_value)
        except ValueError:
            # friendly correction if the input was not numeric
            print("  !! Please type a number (or 'q' to quit).")


# outer loop so the user can try several patients
while True:
    # header so each round is visually separated
    print("-" * 70)
    print("  Enter a patient's vitals (type 'q' at any prompt to quit):")
    print("-" * 70)

    # collect one numeric answer per feature in a dictionary
    user_values = {}
    # track whether the user typed 'q' mid-sequence
    quit_flag = False
    # ask for each feature in the order defined above
    for feature in feature_columns:
        user_input = ask_number("  " + feature_prompts[feature])
        # bail out if the user quit
        if user_input == "q":
            quit_flag = True
            break
        # save the answer for the prediction step
        user_values[feature] = user_input
    # if the user quit mid-sequence, leave the outer loop too
    if quit_flag:
        break

    # build a one-row DataFrame in the exact feature order the scaler expects
    raw_patient = pd.DataFrame([user_values], columns=feature_columns)
    # scale with the same scaler used during training
    scaled_patient = scaler.transform(raw_patient)
    # ask KNN for a 0/1 prediction
    predicted_label = knn_model.predict(scaled_patient)[0]
    # also get the probability for each class so we can show confidence
    probabilities = knn_model.predict_proba(scaled_patient)[0]

    # blank line before the result for breathing room
    print()
    # show a readable label rather than 0/1
    if predicted_label == 1:
        outcome_text = "HEART DISEASE LIKELY"
        confidence_value = probabilities[1]
    else:
        outcome_text = "NO HEART DISEASE"
        confidence_value = probabilities[0]
    # big result line
    print(f"  >>> Prediction: {outcome_text} <<<")
    # confidence breakdown from the K-neighbor vote
    print(f"  KNN confidence: {confidence_value * 100:.0f}% based on 7 nearest neighbors")
    print()

    # offer a second patient without forcing a full restart
    again_answer = input("  Classify another patient? (y/n): ").strip().lower()
    # any answer starting with n ends the outer loop
    if again_answer.startswith("n"):
        break


# ---------------------------------------------------------------------------
# SECTION 5 - Polite exit
# ---------------------------------------------------------------------------

# final friendly message so the program ends cleanly
print("\nThanks for using the KNN Heart Disease Classifier. Take care of your heart.")
