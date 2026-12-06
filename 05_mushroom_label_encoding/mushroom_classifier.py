"""
CSC373 Week 6 - Encoding Your Data
Mushroom Edibility Classifier (Decision Tree + Label Encoding)

Dataset: mushrooms.csv (300 rows, 8 text features + 1 text target) - sits
next to this file. Schema modeled on the UCI Mushroom Classification
dataset hosted on Kaggle.

Run:  python mushroom_classifier.py
"""

# pandas loads the CSV and gives us easy column-by-column operations
import pandas as pd
# LabelEncoder turns text categories into integers the Decision Tree can use
from sklearn.preprocessing import LabelEncoder
# Decision Tree classifier
from sklearn.tree import DecisionTreeClassifier
# train_test_split gives us a fair held-out test set
from sklearn.model_selection import train_test_split
# accuracy_score gives us one clean number to display
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------------------------
# SECTION 1 - Print a user-facing description and directions
# ---------------------------------------------------------------------------

# top banner so the user knows the program has started
print("=" * 70)
# program title
print("   MUSHROOM EDIBILITY CLASSIFIER")
# close the banner
print("=" * 70)
# blank line for readability
print()
# paragraph describing what the program is
print("This program is a small machine learning app that predicts whether a")
# second sentence
print("wild mushroom is EDIBLE or POISONOUS using eight visible features.")
# third sentence - explains the encoding concept
print("Every feature in the dataset is a WORD, not a number (for example")
# fourth sentence
print("'foul' for odor or 'narrow' for gill size). Decision trees only")
# fifth sentence
print("understand numbers, so the program demonstrates LABEL ENCODING -")
# sixth sentence
print("turning each text category into an integer before training the tree.")
# blank line between paragraph and directions
print()
# directions header
print("HOW TO USE:")
# step 1
print("  1. The program loads mushrooms.csv from this folder.")
# step 2
print("  2. It encodes every text column into numbers and trains a tree.")
# step 3
print("  3. It prints the accuracy score on held-out test data.")
# step 4
print("  4. You answer 8 quick questions about a mushroom you found.")
# step 5
print("  5. The program predicts EDIBLE or POISONOUS.")
# step 6 - safety note, since the data is synthetic
print("  NOTE: This is a classroom demo - DO NOT eat wild mushrooms based")
# continuation of safety note
print("        on this program. Always consult a real mycologist.")
# blank line before the work starts
print()


# ---------------------------------------------------------------------------
# SECTION 2 - Load the CSV with pandas
# ---------------------------------------------------------------------------

# read the CSV - pandas pulls the header row automatically
df = pd.read_csv("mushrooms.csv")
# report dataset size so the user sees the data volume
print(f"Loaded mushrooms.csv:  {df.shape[0]} rows  x  {df.shape[1]} columns")
# show the first five rows so the user sees the raw text values
print("\nFirst 5 rows of raw text data:")
print(df.head().to_string(index=False))
# blank line before the encoding step
print()


# ---------------------------------------------------------------------------
# SECTION 3 - Encode every text column into integers
# The core of the program - showing how encoding works
# ---------------------------------------------------------------------------

# dictionary that holds one LabelEncoder per column so we can reuse them later
encoders = {}
# copy the DataFrame so the encoded version is separate from the raw one
encoded_df = df.copy()
# loop over each column name in the DataFrame
for column_name in encoded_df.columns:
    # make a new encoder for this column
    column_encoder = LabelEncoder()
    # fit the encoder on the column's unique values then transform the column
    encoded_df[column_name] = column_encoder.fit_transform(
        encoded_df[column_name].astype(str)
    )
    # save the encoder so we can reuse it when a user types an answer later
    encoders[column_name] = column_encoder
# report that encoding finished so the user sees progress
print("Encoding complete. Preview of encoded data:")
# show the same five rows, now as integers, so the user sees the transformation
print(encoded_df.head().to_string(index=False))
# blank line before training starts
print()


# ---------------------------------------------------------------------------
# SECTION 4 - Split features (X) from target (y), then train the tree
# ---------------------------------------------------------------------------

# every column except the final 'edibility' column is a feature
feature_columns = [c for c in encoded_df.columns if c != "edibility"]
# X is the feature matrix - the tree uses these to predict
X = encoded_df[feature_columns]
# y is the target - what we want the tree to learn
y = encoded_df["edibility"]

# hold out 20 percent for a fair accuracy score
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# create the Decision Tree with a modest depth to avoid overfitting
mushroom_model = DecisionTreeClassifier(max_depth=5, random_state=42)
# fit the tree on the training data
mushroom_model.fit(X_train, y_train)
# get predictions for the held-out test set
test_predictions = mushroom_model.predict(X_test)
# compute a single accuracy number
model_accuracy = accuracy_score(y_test, test_predictions)

# big visible accuracy line so it is easy to find
print("=" * 70)
print(f"   MODEL ACCURACY ON HELD-OUT TEST SET:  {model_accuracy * 100:.1f}%")
print("=" * 70)
print()


# ---------------------------------------------------------------------------
# SECTION 5 - Let the user classify their own mushroom
# ---------------------------------------------------------------------------

# small helper that asks the user to pick from a valid list of categories
def ask_category(column_name):
    # grab the list of unique strings that were in the training data
    valid_choices = sorted(df[column_name].astype(str).unique().tolist())
    # loop until the user types a valid value or quits
    while True:
        # prompt shows the column name and the legal options
        print(f"  {column_name} options: {', '.join(valid_choices)}")
        # pull the user's raw answer
        answer = input(f"  Enter {column_name} (or 'q' to quit): ").strip().lower()
        # let the user bail out cleanly
        if answer == "q":
            return "q"
        # if they typed a valid option we return it as-is
        if answer in valid_choices:
            return answer
        # friendly correction if the answer was not in the list
        print("  !! That was not one of the options. Try again.\n")


# outer loop so the user can classify more than one mushroom
while True:
    # header to make each round feel like a fresh attempt
    print("-" * 70)
    print("  Describe your mushroom (8 questions):")
    print("-" * 70)

    # collect one answer per feature, bailing out if the user types 'q'
    user_answers = {}
    quit_flag = False
    for feature in feature_columns:
        user_value = ask_category(feature)
        if user_value == "q":
            quit_flag = True
            break
        user_answers[feature] = user_value
    # if the user quit mid-sequence, break out of the outer loop too
    if quit_flag:
        break

    # build a one-row DataFrame with the raw text answers
    raw_row = pd.DataFrame([user_answers])
    # encode every cell using the encoders we saved during training
    for column in feature_columns:
        raw_row[column] = encoders[column].transform(
            raw_row[column].astype(str)
        )
    # ask the tree for a prediction - [0] pulls the single integer out
    predicted_int = mushroom_model.predict(raw_row)[0]
    # reverse the encoder so the prediction is a readable word not a number
    predicted_label = encoders["edibility"].inverse_transform(
        [predicted_int]
    )[0]
    # also pull the confidence so the user sees how sure the tree is
    class_probabilities = mushroom_model.predict_proba(raw_row)[0]
    # zip the class names with their probabilities for display
    probability_text = ", ".join(
        f"{encoders['edibility'].inverse_transform([i])[0]} "
        f"{class_probabilities[i]*100:.0f}%"
        for i in range(len(class_probabilities))
    )

    # blank line before the result for breathing room
    print()
    # big result line using all-caps so it stands out
    print(f"  >>> Prediction: {predicted_label.upper()} <<<")
    # show the confidence breakdown so the user knows how sure the tree is
    print(f"  Confidence: {probability_text}")
    print()

    # offer another round so the user does not have to restart
    again_answer = input("  Classify another mushroom? (y/n): ").strip().lower()
    # any answer that starts with n ends the loop
    if again_answer.startswith("n"):
        break


# ---------------------------------------------------------------------------
# SECTION 6 - Polite exit
# ---------------------------------------------------------------------------

# final message so the program does not just silently end
print("\nThanks for using the Mushroom Classifier. Stay safe out there!")
