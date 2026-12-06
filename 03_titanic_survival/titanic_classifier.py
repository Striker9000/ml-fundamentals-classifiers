"""
CSC373 Week 5 - Playing with Pandas
Titanic Survival Predictor (Decision Tree + tkinter UI)

Dataset:  Titanic.csv (pulled from Kaggle, sits next to this file)
Image:    titanic-sinking.jpg (plain gradient background)
Run:      python titanic_classifier.py
"""

# standard library - os is used to find the image sitting next to this script
import os
# tkinter is Python's built-in GUI toolkit - we use it for the front end
import tkinter as tk
# ttk gives us nicer-looking combobox dropdowns for fixed-choice inputs
from tkinter import ttk
# pandas loads and scrubs the CSV
import pandas as pd
# bring in the Decision Tree
from sklearn.tree import DecisionTreeClassifier
# bring in the split helper so we can score the model honestly
from sklearn.model_selection import train_test_split
# bring in accuracy_score so the GUI can display a single honest number
from sklearn.metrics import accuracy_score
# Pillow gives tkinter the ability to show JPG files as a real background image
from PIL import Image, ImageTk


# ---------------------------------------------------------------------------
# SECTION 1 - Print a description + directions the moment the program starts
# A printed paragraph explaining the program plus directions for a
# first-time user, shown in the terminal before the GUI opens.
# ---------------------------------------------------------------------------

# top border so the user's eye lands on the intro
print("=" * 70)
# program title
print("   TITANIC SURVIVAL PREDICTOR  -  CSC373 Week 5")
# close the banner with the same border
print("=" * 70)
# blank line for readability
print()
# first sentence - what the program is
print("This program is a machine learning app that guesses whether a Titanic")
# second sentence - which library does the heavy lifting
print("passenger would have survived the 1912 shipwreck. It uses pandas to")
# third sentence - name the classifier type so the user knows what runs underneath
print("load the Titanic.csv file, a Decision Tree from scikit-learn as the")
# fourth sentence - what the user does
print("classifier, and a tkinter window where you enter a passenger profile.")
# blank line between paragraph and directions
print()
# directions heading
print("HOW TO USE:")
# direction 1
print("  1. A window with a Titanic background image will open in a second.")
# direction 2
print("  2. Pick the passenger's class, type their age, pick sex, and")
# direction 2 continuation
print("     pick how many siblings or a spouse were on board.")
# direction 3
print("  3. Click the 'Predict Survival' button.")
# direction 4
print("  4. The result (Survived or Did Not Survive) appears under the button.")
# blank line before the rest of the terminal output
print()


# ---------------------------------------------------------------------------
# SECTION 2 - Load the dataset with pandas
# Titanic has 891 rows and 12 columns.
# ---------------------------------------------------------------------------

# read the CSV into a DataFrame - pandas parses the header row for free
df = pd.read_csv("Titanic.csv")
# tell the user how big the dataset is
print(f"Loaded Titanic.csv:  {df.shape[0]} rows  x  {df.shape[1]} columns")


# ---------------------------------------------------------------------------
# SECTION 3 - Scrub the data
# Columns fed to the tree must be numeric and non-blank.
# Titanic has missing ages and a string Sex column, so we fix both.
# ---------------------------------------------------------------------------

# some Age values are NaN; fill the blanks with the median age (28 on Titanic)
df["Age"] = df["Age"].fillna(df["Age"].median())
# Sex is "male"/"female" as strings - the CSV uses lowercase, so we map both
# cases to numbers 0 and 1 so the Decision Tree can use them
df["Sex"] = df["Sex"].astype(str).str.lower().map({"male": 0, "female": 1})
# final safety net - if any Sex rows were unexpected, fall back to 0 (male)
df["Sex"] = df["Sex"].fillna(0).astype(int)


# ---------------------------------------------------------------------------
# SECTION 4 - Pick the features (X) and the target (y)
# Target: Survived (0 = died, 1 = lived)
# Features: passenger class, age, sex, number of siblings/spouse on board
# ---------------------------------------------------------------------------

# list of columns we will feed into the tree - keep numeric ones only
feature_columns = ["Pclass", "Age", "Sex", "SibSp"]
# X is the feature matrix - one row per passenger, one column per feature
X = df[feature_columns]
# y is the target vector - what we want to predict for each passenger
y = df["Survived"]


# ---------------------------------------------------------------------------
# SECTION 5 - Train/test split, train the tree, score it
# ---------------------------------------------------------------------------

# hold out 20 percent of the passengers so we can score the model fairly
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# create an empty Decision Tree - random_state makes the result repeatable
# max_depth=4 prevents the tree from overfitting the small 891-row dataset;
# an uncapped tree memorized tiny leaves and missed the obvious pattern that
# first-class young females overwhelmingly survived.
titanic_model = DecisionTreeClassifier(max_depth=4, random_state=42)
# fit the tree on the training data so it learns the splits
titanic_model.fit(X_train, y_train)
# predict survival for the held-out test set
test_predictions = titanic_model.predict(X_test)
# turn those predictions into a single accuracy number
model_accuracy = accuracy_score(y_test, test_predictions)
# report the score to the terminal so the user sees it before the GUI opens
print(f"Model accuracy on held-out test set: {model_accuracy * 100:.1f}%")
print()

# compute which features mattered most so we can show the user the "why"
feature_importance_pairs = sorted(
    zip(feature_columns, titanic_model.feature_importances_),
    key=lambda pair: -pair[1],
)
# turn the sorted pairs into a single readable line of text
importance_text = "  |  ".join(
    f"{name}: {score*100:.0f}%" for name, score in feature_importance_pairs
)


# ---------------------------------------------------------------------------
# SECTION 6 - Build the tkinter GUI with the Titanic image as background
# Layout uses a Canvas so the image sits behind everything and input widgets
# float on top with their own readable backgrounds.
# ---------------------------------------------------------------------------

# window size chosen to match the image aspect and leave room for all rows
WINDOW_W = 560
WINDOW_H = 640

# create the main window
root = tk.Tk()
# window title shown in the OS title bar
root.title("Titanic Survival Predictor")
# lock the window to the exact size we designed the layout for
root.geometry(f"{WINDOW_W}x{WINDOW_H}")
# disable resize so the image background never gets stretched weirdly
root.resizable(False, False)

# find titanic-sinking.jpg next to this script so it works no matter the cwd
script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, "titanic-sinking.jpg")

# load the raw image with Pillow so we can do a proper cover-fit resize
raw_image = Image.open(image_path)
# figure out a scale factor that covers the whole window (like CSS cover)
source_width, source_height = raw_image.size
cover_scale = max(WINDOW_W / source_width, WINDOW_H / source_height)
# scale up with Lanczos so the image stays crisp
scaled_width = int(source_width * cover_scale)
scaled_height = int(source_height * cover_scale)
scaled_image = raw_image.resize((scaled_width, scaled_height), Image.LANCZOS)
# center-crop the scaled image down to the window size
crop_left = (scaled_width - WINDOW_W) // 2
crop_top = (scaled_height - WINDOW_H) // 2
cropped_image = scaled_image.crop(
    (crop_left, crop_top, crop_left + WINDOW_W, crop_top + WINDOW_H)
)
# convert to a tkinter-friendly PhotoImage
background_photo = ImageTk.PhotoImage(cropped_image)

# canvas that holds the image and every widget stacked on top of it
canvas = tk.Canvas(root, width=WINDOW_W, height=WINDOW_H, highlightthickness=0)
# fill the whole window with the canvas
canvas.pack(fill="both", expand=True)
# paint the background image anchored at the top-left corner
canvas.create_image(0, 0, image=background_photo, anchor="nw")


# small helper that draws white text with a dark shadow so it stays readable
# against bright spots in the Titanic photo (stars, water reflection, etc.)
def draw_shadow_text(center_x, center_y, text, font, fill="white"):
    # shadow first, offset 2px right and down
    canvas.create_text(center_x + 2, center_y + 2, text=text, font=font, fill="black")
    # main text on top of the shadow
    canvas.create_text(center_x, center_y, text=text, font=font, fill=fill)


# big title floats across the top of the background
draw_shadow_text(WINDOW_W // 2, 30, "Titanic Survival Predictor", ("Arial", 22, "bold"))
# subtitle showing the model's accuracy so the user sees it at a glance
draw_shadow_text(
    WINDOW_W // 2,
    62,
    f"Decision Tree accuracy: {model_accuracy * 100:.1f}%",
    ("Arial", 12, "bold"),
)


# StringVars hold the user's answers so we can read them in the predict function
pclass_var = tk.StringVar(value="3")
age_var = tk.StringVar(value="30")
sex_var = tk.StringVar(value="male")
sibsp_var = tk.StringVar(value="0")


# labels sit on the left with a navy background so they stand out from the photo
LABEL_BG = "#001440"
LABEL_FG = "white"


# helper that places one labelled input row onto the canvas at a given y
def add_input_row(row_y, label_text, string_var, options=None):
    # descriptive label with fixed width so all rows line up
    label_widget = tk.Label(
        canvas,
        text=label_text,
        width=22,
        anchor="w",
        bg=LABEL_BG,
        fg=LABEL_FG,
        font=("Arial", 11, "bold"),
    )
    # drop the label onto the canvas at the starting x/y
    canvas.create_window(30, row_y, window=label_widget, anchor="nw")
    # pick the right input widget based on whether options were given
    if options is not None:
        input_widget = ttk.Combobox(
            canvas,
            textvariable=string_var,
            values=options,
            state="readonly",
            width=16,
        )
    else:
        input_widget = tk.Entry(canvas, textvariable=string_var, width=18)
    # drop the input widget onto the canvas next to its label
    canvas.create_window(280, row_y, window=input_widget, anchor="nw")


# first input row - passenger class
add_input_row(110, "Passenger Class (1-3):", pclass_var, options=["1", "2", "3"])
# second input row - age
add_input_row(160, "Age (years):", age_var)
# third input row - sex drop-down
add_input_row(210, "Sex:", sex_var, options=["male", "female"])
# fourth input row - siblings/spouse count
add_input_row(
    260,
    "Siblings/Spouse Aboard:",
    sibsp_var,
    options=[str(n) for n in range(9)],
)


# ---------------------------------------------------------------------------
# SECTION 7 - The predict() function that runs when the user clicks the button
# ---------------------------------------------------------------------------

def predict_survival():
    # wrap the logic in try/except so bad input does not crash the whole app
    try:
        # pull the class as an int - pandas expects a number not a string
        pclass_value = int(pclass_var.get())
        # pull the age as a float so decimals like 30.5 work
        age_value = float(age_var.get())
        # turn the sex drop-down value into the same 0/1 encoding we trained on
        sex_value = 0 if sex_var.get().lower() == "male" else 1
        # sibsp is an integer count of relatives on board
        sibsp_value = int(sibsp_var.get())
    except ValueError:
        # friendly yellow warning in the result label if the user typed garbage
        result_label.config(
            text="Please enter a valid age (numbers only).",
            fg="yellow",
        )
        # stop here - do not ask the model anything until the input is clean
        return

    # build a one-row DataFrame so the column names match what the model saw
    passenger_frame = pd.DataFrame(
        [[pclass_value, age_value, sex_value, sibsp_value]],
        columns=feature_columns,
    )
    # ask the Decision Tree to predict 0 (died) or 1 (survived)
    survival_prediction = titanic_model.predict(passenger_frame)[0]
    # also grab the probability so the user sees the model's confidence
    survival_probability = titanic_model.predict_proba(passenger_frame)[0][1]

    # show a green message for survivors
    if survival_prediction == 1:
        result_label.config(
            text=f"Prediction: SURVIVED  ({survival_probability*100:.0f}% confident)",
            fg="lime",
            font=("Arial", 16, "bold"),
        )
    # show a red message for non-survivors
    else:
        result_label.config(
            text=f"Prediction: DID NOT SURVIVE  "
                 f"({(1 - survival_probability)*100:.0f}% confident)",
            fg="red",
            font=("Arial", 16, "bold"),
        )


# predict button - sits under the inputs in the center of the window
predict_button = tk.Button(
    canvas,
    text="Predict Survival",
    command=predict_survival,
    bg="white",
    fg="navy",
    font=("Arial", 14, "bold"),
    activebackground="lightblue",
    activeforeground="navy",
)
# drop the button on the canvas centered horizontally, below the input rows
canvas.create_window(WINDOW_W // 2, 330, window=predict_button)

# result label floats below the button - the predict function rewrites its text
result_label = tk.Label(
    canvas,
    text="Fill in the fields and click 'Predict Survival'.",
    bg=LABEL_BG,
    fg="white",
    font=("Arial", 12, "bold"),
    padx=10,
    pady=6,
)
# drop the result label on the canvas under the button
canvas.create_window(WINDOW_W // 2, 395, window=result_label)

# feature importance line near the bottom so the user sees the "why"
importance_label = tk.Label(
    canvas,
    text=f"Top features: {importance_text}",
    bg=LABEL_BG,
    fg="white",
    font=("Arial", 10, "bold"),
    padx=8,
    pady=4,
)
# drop the importance label near the bottom of the window
canvas.create_window(WINDOW_W // 2, WINDOW_H - 40, window=importance_label)


# ---------------------------------------------------------------------------
# SECTION 8 - Start the tkinter event loop
# This must be the LAST thing in the script because it blocks until the
# window is closed. We stash the PhotoImage on root so Python's garbage
# collector does not eat the background image while the window is open.
# ---------------------------------------------------------------------------

# stash a reference to the PhotoImage so it is not garbage-collected
root.background_photo_ref = background_photo
# hand control over to tkinter so the GUI can listen for clicks and key presses
root.mainloop()
