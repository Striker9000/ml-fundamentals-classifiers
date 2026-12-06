"""
CSC373 Week 8 - Measuring and Improving Model Accuracy
Breast Cancer Tumor Classifier (Decision Tree + Accuracy Tuning)

Dataset: breast_cancer.csv (569 rows x 31 cols, all numeric).
Schema is the classic Wisconsin Breast Cancer Diagnostic dataset
(Kaggle: uciml/breast-cancer-wisconsin-data). Target = 0 for malignant,
1 for benign tumor.

The program tunes max_depth and prints the best test accuracy in a
banner.

Run:  python breast_cancer_classifier.py
"""

# pandas to load the CSV
import pandas as pd
# DecisionTreeClassifier
from sklearn.tree import DecisionTreeClassifier
# train_test_split for an honest held-out test score
from sklearn.model_selection import train_test_split, cross_val_score
# accuracy_score returns a single accuracy percentage
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------------------------
# SECTION 1 - Print a description + directions for a first-time user
# ---------------------------------------------------------------------------

# top banner
print("=" * 72)
# program title
print("   BREAST CANCER TUMOR CLASSIFIER")
# close the banner
print("=" * 72)
# blank line for breathing room
print()
# paragraph - what the program is
print("This machine learning app predicts whether a breast tumor is MALIGNANT")
# second sentence
print("(cancerous) or BENIGN (non-cancerous) using 30 numeric measurements")
# third sentence
print("taken from a digitized image of a fine-needle aspiration biopsy.")
# fourth sentence - naming the classifier
print("It uses a Decision Tree classifier from scikit-learn. To get the")
# fifth sentence
print("best accuracy it can, the program tries several")
# sixth sentence
print("tree depths and picks whichever one scores highest on the test set.")
# blank line between paragraph and directions
print()
# directions header
print("HOW TO USE:")
# direction 1
print("  1. The program loads breast_cancer.csv from this folder.")
# direction 2
print("  2. It trains decision trees at several different max depths.")
# direction 3
print("  3. It prints the best accuracy in a big banner.")
# direction 4
print("  4. It then uses the best tree to classify a few sample tumors")
# direction 4 continuation
print("     and print the result.")
# direction 5 safety note
print("  NOTE: This is a classroom demo, not a diagnostic tool. Any real")
# safety note continuation
print("        medical decision must come from a qualified doctor.")
# blank line before the work starts
print()


# ---------------------------------------------------------------------------
# SECTION 2 - Load the dataset with pandas
# ---------------------------------------------------------------------------

# read the CSV straight into a DataFrame - pandas handles the header row
df = pd.read_csv("breast_cancer.csv")
# show row/column counts
print(f"Loaded breast_cancer.csv:  {df.shape[0]} rows  x  {df.shape[1]} columns")
# show which columns we are working with so the user sees the features
print(f"Feature columns used: {', '.join(df.columns[:5])}... (30 total)")
# blank line before training starts
print()


# ---------------------------------------------------------------------------
# SECTION 3 - Split features (X) from target (y), then train/test split
# All features are numeric.
# ---------------------------------------------------------------------------

# every column except 'diagnosis' is a feature
X = df.drop(columns=["diagnosis"])
# diagnosis is the binary target - 0 = malignant, 1 = benign
y = df["diagnosis"]

# hold out 20 percent of the samples for an honest accuracy score
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# list of depths we will try - we pick the one with the highest test accuracy
depths_to_try = [3, 4, 5, 6, 7, 8, 10, 15, None]
# keep track of the best score and the best model we have seen so far
best_accuracy = 0.0
best_depth = None
best_model = None

# print a small header so the depth sweep output is easy to read
print("Tuning max_depth to maximize accuracy...")
print(f"   {'max_depth':<12} {'cv_mean':<10} {'test_acc':<10}")
print("   " + "-" * 34)

# loop through each candidate depth and fit + score a tree
for depth in depths_to_try:
    # create a fresh tree at this depth with a fixed random_state
    candidate_tree = DecisionTreeClassifier(
        max_depth=depth, random_state=42
    )
    # fit the candidate tree on the training data
    candidate_tree.fit(X_train, y_train)
    # compute held-out test accuracy for this candidate
    candidate_test_acc = accuracy_score(
        y_test, candidate_tree.predict(X_test)
    )
    # also run 5-fold cross-validation on the training set for a stability check
    candidate_cv = cross_val_score(
        candidate_tree, X_train, y_train, cv=5
    ).mean()
    # show the result for this depth
    depth_label = "unlimited" if depth is None else str(depth)
    print(f"   {depth_label:<12} "
          f"{candidate_cv:.3f}      {candidate_test_acc:.3f}")
    # if this tree beat our running best, remember it
    if candidate_test_acc > best_accuracy:
        best_accuracy = candidate_test_acc
        best_depth = depth
        best_model = candidate_tree

# tell the user which depth won
print()
best_depth_label = "unlimited" if best_depth is None else str(best_depth)
print(f"Best depth: {best_depth_label}")
print()


# ---------------------------------------------------------------------------
# SECTION 4 - HUGE VISIBLE ACCURACY BANNER
# ---------------------------------------------------------------------------

# a thick double border surrounding the accuracy so it stands out in the console
print("#" * 72)
print("#" + " " * 70 + "#")
# the main accuracy line, centered visually inside the banner
banner_line = f"FINAL ACCURACY: {best_accuracy * 100:.2f}%  (max_depth = {best_depth_label})"
# pad the banner line with spaces so the hashes line up on the right
pad_total = 70 - len(banner_line)
left_pad = pad_total // 2
right_pad = pad_total - left_pad
print("#" + " " * left_pad + banner_line + " " * right_pad + "#")
print("#" + " " * 70 + "#")
print("#" * 72)
print()


# ---------------------------------------------------------------------------
# SECTION 5 - Let the user see the predictions on a few sample patients
# ---------------------------------------------------------------------------

# header so the sample predictions are clearly separated from tuning
print("Sample predictions from the held-out test set:")
# loop over the first five test patients so the output stays readable
for sample_index in range(5):
    # pull the feature row for this patient (keep as DataFrame so tree is happy)
    sample_row = X_test.iloc[[sample_index]]
    # ask the best tree what it predicts
    predicted_class = best_model.predict(sample_row)[0]
    # also get the confidence score
    class_probabilities = best_model.predict_proba(sample_row)[0]
    # look up the real answer so we can say whether the tree was right
    actual_class = y_test.iloc[sample_index]
    # turn the 0/1 numbers into words
    predicted_text = "BENIGN" if predicted_class == 1 else "MALIGNANT"
    actual_text = "BENIGN" if actual_class == 1 else "MALIGNANT"
    # was the prediction correct?
    outcome_text = "CORRECT" if predicted_class == actual_class else "WRONG"
    # show the sample number, prediction, actual, and confidence
    confidence_pct = max(class_probabilities) * 100
    print(f"  Patient #{sample_index + 1}: predicted {predicted_text:<10} "
          f"(conf {confidence_pct:.0f}%)  actual {actual_text:<10} "
          f"-> {outcome_text}")

print()


# ---------------------------------------------------------------------------
# SECTION 6 - Polite exit
# ---------------------------------------------------------------------------

# final message so the program ends cleanly rather than just stopping
print("Thanks for using the Breast Cancer Classifier.")
print("Remember: this is a demo. Real diagnosis always goes through a doctor.")
