"""
CSC373 Week 3 - Your First ML Application
Fighter vs. Bomber Classifier (Decision Tree)

Run:  python fighter_bomber_classifier.py
"""

# bring in sklearn's decision-tree classifier so we can train a simple model
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# SECTION 1 - Tell the user what this program does
# ---------------------------------------------------------------------------

# print a banner so the user sees where the program starts
print("=" * 60)
# print the program title on the first line of the banner
print("  WWII RADAR CLASSIFIER - FIGHTER vs. BOMBER")
# close the banner with the same divider so the intro visually stands out
print("=" * 60)

# blank line for readability
print()
# one-paragraph description of the program so a first-time user understands it
print("This program pretends to be a WWII-era radar screen.")
# explain how the model learns so the user knows machine learning is involved
print("It uses a Decision Tree (scikit-learn) trained on six known planes.")
# explain what the user will be asked to do next in plain language
print("You give it an aircraft's wingspan and fuselage length (in meters),")
# close the description with the output the user will see
print("and it predicts whether the blip is a FIGHTER or a BOMBER.")
# blank line to separate intro from directions
print()


# ---------------------------------------------------------------------------
# SECTION 2 - User directions
# ---------------------------------------------------------------------------

# print a smaller divider so the directions section is easy to spot
print("-" * 60)
# label the block so the user knows these are instructions
print("  DIRECTIONS")
# close the divider the same way
print("-" * 60)
# step 1 of the directions - tells the user what to type first
print("  1. Type the plane's WINGSPAN in meters, then press Enter.")
# step 2 of the directions - tells the user what comes next
print("  2. Type the plane's FUSELAGE LENGTH in meters, then press Enter.")
# step 3 of the directions - tells the user what the program will do
print("  3. The radar will say FIGHTER or BOMBER.")
# step 4 of the directions - how to exit cleanly
print("  4. Type 'q' at any prompt to quit.")
# blank line before we start the real work
print()


# ---------------------------------------------------------------------------
# SECTION 3 - Training data
# Six sample planes; three bombers and three fighters
# Columns: [wingspan_meters, fuselage_length_meters]
# Labels:   0 = Bomber, 1 = Fighter
# ---------------------------------------------------------------------------

# training features - each row is one plane's measurements
training_features = [
    [42, 60],   # a large bomber - wide wings, long body
    [35, 55],   # another bomber - still wide and long
    [29, 35],   # a smaller bomber but still bigger than a fighter
    [23, 24],   # a fighter - short wings, short fuselage
    [26, 28],   # another fighter in the same size range
    [22, 25],   # a third fighter
]

# training labels - 0 means Bomber, 1 means Fighter, in the same order as above
training_labels = [0, 0, 0, 1, 1, 1]

# a tiny lookup so we can turn the numeric prediction into a friendly word
label_names = {0: "BOMBER", 1: "FIGHTER"}


# ---------------------------------------------------------------------------
# SECTION 4 - Build and train the decision tree
# ---------------------------------------------------------------------------

# create the empty classifier with a fixed random_state so results are repeatable
radar_model = DecisionTreeClassifier(random_state=42)
# fit the classifier to our six training examples
radar_model = radar_model.fit(training_features, training_labels)
# tell the user training is complete so they know the radar is online
print("Radar trained on 6 known aircraft. System online.\n")


# ---------------------------------------------------------------------------
# SECTION 5 - Interactive prediction loop
# Keeps asking for planes until the user types 'q' to quit
# ---------------------------------------------------------------------------

# loop forever; we break out when the user types 'q'
while True:

    # ask the user for the wingspan value
    wingspan_input = input("Enter wingspan in meters (or 'q' to quit): ")
    # if the user typed q or Q, leave the loop
    if wingspan_input.lower() == "q":
        break

    # ask the user for the fuselage length value
    fuselage_input = input("Enter fuselage length in meters (or 'q' to quit): ")
    # same quit check as above, applied to the second prompt
    if fuselage_input.lower() == "q":
        break

    # wrap the conversion in try/except so typos don't crash the program
    try:
        # turn the wingspan string into a number the model can use
        wingspan_value = float(wingspan_input)
        # turn the fuselage string into a number the model can use
        fuselage_value = float(fuselage_input)
    except ValueError:
        # friendly message if the user typed letters instead of a number
        print("  !! Please type numbers only (e.g. 25 or 25.5).\n")
        # skip the rest of this loop turn and ask again
        continue

    # wrap the two values in a list of one row so sklearn is happy
    new_plane = [[wingspan_value, fuselage_value]]

    # ask the model to predict a 0 or 1 for the new plane
    prediction = radar_model.predict(new_plane)
    # turn the numeric prediction into the human-readable label
    prediction_label = label_names[int(prediction[0])]

    # print a short gap so the result stands out from the input prompts
    print()
    # show the classification alongside the numbers the user typed
    print(f"  Radar says: {prediction_label}  (wingspan {wingspan_value} m, "
          f"fuselage {fuselage_value} m)")
    # extra blank line so the next prompt is not crowded
    print()


# ---------------------------------------------------------------------------
# SECTION 6 - Polite exit
# ---------------------------------------------------------------------------

# final message so the user knows the program ended cleanly rather than crashed
print("\nRadar shutting down. Good luck out there, pilot.")
