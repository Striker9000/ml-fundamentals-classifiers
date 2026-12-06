"""
CSC373 Week 4 - Build Your Own ML Classifier Using a SciKit Learn Toy Dataset
Iris Flower Classifier (Decision Tree)

Run:  python iris_classifier.py
"""

# bring in the load_iris helper so we can grab the built-in toy dataset
from sklearn.datasets import load_iris
# bring in the Decision Tree classifier
from sklearn.tree import DecisionTreeClassifier
# bring in the train/test split helper so we can score the model honestly
from sklearn.model_selection import train_test_split
# bring in accuracy_score so we can report one number that sums up performance
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------------------------
# SECTION 1 - Welcome message + program description
# A paragraph of print() statements telling the user what the program does
# ---------------------------------------------------------------------------

# print a visual top border so the user's eye lands on the intro
print("=" * 70)
# print the title on the first line of the banner
print("   IRIS FLOWER CLASSIFIER  -  CSC373 Week 4")
# close the banner with the same border
print("=" * 70)
# blank line after the banner so the paragraph has breathing room
print()
# first sentence of the description - what the program IS
print("This program is a small machine learning app that can tell one species")
# second sentence - what dataset it uses and why we picked it
print("of iris flower from another. It uses the famous Iris toy dataset that")
# third sentence - name the library and classifier so the user knows what runs underneath
print("ships with the scikit-learn library and a Decision Tree classifier.")
# fourth sentence - how the program actually learns
print("The program trains on 80 percent of the 150 flowers, tests on the")
# fifth sentence - what the user will see and do
print("other 20 percent, reports how accurate it is, and then lets YOU enter")
# final sentence of the paragraph - what the user is about to do
print("your own flower's measurements so it can guess the species.")
# blank line between the paragraph and the directions
print()


# ---------------------------------------------------------------------------
# SECTION 2 - Directions for the user
# Directions so a first-time user is not lost
# ---------------------------------------------------------------------------

# divider to visually separate directions from the paragraph above
print("-" * 70)
# label the block so the user knows instructions follow
print("  HOW TO USE THIS PROGRAM")
# close the divider with the same line
print("-" * 70)
# step 1 - remind the user that the model trains on its own first
print("  1. Wait a second while the Decision Tree trains on 120 flowers.")
# step 2 - tell the user an accuracy score appears after training
print("  2. Read the accuracy score (it is usually well above 90 percent).")
# step 3 - tell the user that they will be asked for four inputs
print("  3. When asked, type four numbers in centimeters: sepal length,")
# continuation of step 3 listing the remaining three measurements
print("     sepal width, petal length, petal width. Press Enter after each.")
# step 4 - tell the user what comes out at the end
print("  4. The program will predict Setosa, Versicolor, or Virginica.")
# step 5 - exit instructions so they are not stuck
print("  5. Type 'q' at any prompt to quit cleanly.")
# blank line before real work starts
print()


# ---------------------------------------------------------------------------
# SECTION 3 - Load the toy dataset
# load_iris returns a "Bunch" object - we pull the pieces we need
# ---------------------------------------------------------------------------

# pull the whole iris dataset into memory as a Bunch
iris_data = load_iris()
# X is our feature matrix - 150 rows, 4 columns (the four measurements)
X = iris_data.data
# y is our target vector - 150 numbers where 0/1/2 map to the three species
y = iris_data.target
# grab the human-readable species names so we can show them to the user
species_names = iris_data.target_names
# grab the human-readable feature names so we can prompt correctly
feature_names = iris_data.feature_names

# tell the user how big the dataset is so they understand the scale
print(f"Dataset loaded: {X.shape[0]} flowers, {X.shape[1]} measurements each.")
# show the species it can tell apart so the user knows the output space
print(f"Species it can classify: {', '.join(species_names)}.")
# blank line before we start splitting/training
print()


# ---------------------------------------------------------------------------
# SECTION 4 - Split the data, train the tree, score the tree
# random_state=42 keeps the result stable every run so the demo is repeatable
# ---------------------------------------------------------------------------

# split 80 percent of the rows into training, 20 percent into testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# create the empty decision tree with a small max_depth to avoid overfitting
iris_model = DecisionTreeClassifier(max_depth=3, random_state=42)
# fit the tree on the training data so it learns the splits
iris_model.fit(X_train, y_train)
# make the tree predict labels for the held-out test set
test_predictions = iris_model.predict(X_test)
# compare the predictions with the real labels to get an accuracy percentage
test_accuracy = accuracy_score(y_test, test_predictions)

# tell the user how well the model did so they trust the predictions that follow
print(f"Training complete. Model accuracy on held-out test set: "
      f"{test_accuracy * 100:.1f}%")
# blank line before interactive section
print()


# ---------------------------------------------------------------------------
# SECTION 5 - Let the user classify their own flower
# ---------------------------------------------------------------------------

# a small helper that keeps asking until the user types a valid number or quits
def ask_for_number(prompt_text):
    # loop forever until we return either a float or the 'q' sentinel
    while True:
        # show the prompt and grab whatever the user typed as a raw string
        raw_value = input(prompt_text)
        # honor the quit option the directions promised
        if raw_value.strip().lower() == "q":
            # return the sentinel string so the caller can stop the program
            return "q"
        # try to convert the string to a float so the model can use it
        try:
            # float() handles whole numbers AND decimals like 5.1
            return float(raw_value)
        except ValueError:
            # friendly nudge if the user typed letters or left it blank
            print("  !! Please type a number in centimeters (example: 5.1).")


# outer loop so the user can classify more than one flower per session
while True:

    # header so the user knows the input section is starting over
    print("-" * 70)
    print("  Enter your own flower's measurements (in centimeters):")
    print("-" * 70)

    # collect the first measurement using the helper defined above
    sepal_length = ask_for_number(f"  {feature_names[0]}: ")
    # break out if the user typed q at this prompt
    if sepal_length == "q":
        break
    # collect the second measurement
    sepal_width = ask_for_number(f"  {feature_names[1]}: ")
    # same quit-check for this prompt
    if sepal_width == "q":
        break
    # collect the third measurement
    petal_length = ask_for_number(f"  {feature_names[2]}: ")
    # same quit-check for this prompt
    if petal_length == "q":
        break
    # collect the fourth and final measurement
    petal_width = ask_for_number(f"  {feature_names[3]}: ")
    # same quit-check for this prompt
    if petal_width == "q":
        break

    # pack the four numbers into a 2D list because sklearn expects rows
    user_flower = [[sepal_length, sepal_width, petal_length, petal_width]]
    # ask the trained tree which species this looks like
    user_prediction = iris_model.predict(user_flower)
    # turn the number 0/1/2 into the readable species name
    predicted_species = species_names[int(user_prediction[0])]
    # also get the probability the tree assigns to each species
    probability_row = iris_model.predict_proba(user_flower)[0]

    # blank line before the result so it does not crowd the prompt
    print()
    # show the winning species in a friendly sentence
    print(f"  >>> Predicted species: {predicted_species.upper()} <<<")
    # also show the confidence so the user has context for the answer
    confidence_text = ", ".join(
        # for each species, print "name: XX%"
        f"{species_names[i]} {probability_row[i]*100:.0f}%"
        for i in range(len(species_names))
    )
    # print the confidence breakdown on its own line
    print(f"  Confidence: {confidence_text}")
    # blank line before asking for another flower
    print()

    # ask the user if they want to go again - saves them having to type q
    again_answer = input("  Classify another flower? (y/n): ").strip().lower()
    # any answer starting with n ends the loop
    if again_answer.startswith("n"):
        break


# ---------------------------------------------------------------------------
# SECTION 6 - exit
# ---------------------------------------------------------------------------

# final message so the user knows the program ended cleanly
print("\nThanks for using the Iris Classifier. Happy botanizing!")
