import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# ==============================================================================
# PART A: CNN IMAGE CLASSIFICATION (MNIST DATASET)
# ==============================================================================
def run_cnn_part():
    st.title("Part A: MNIST Handwritten Digit Classification (CNN)")
    st.write(
        "This section loads the MNIST dataset (0–9 handwritten digits), "
        "preprocesses the images, trains a Convolutional Neural Network, "
        "and evaluates its performance on test data."
    )

    # 1. Load Dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    class_names = [str(i) for i in range(10)]

    st.subheader("1. Dataset Overview")
    st.write(f"**Training samples:** {x_train.shape[0]} | **Image shape:** {x_train.shape[1:]}")
    st.write(f"**Test samples:** {x_test.shape[0]} | **Classes:** {', '.join(class_names)}")

    # Show Sample Images
    st.subheader("2. Sample Images from Dataset")
    fig_samples, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x_train[i], cmap="gray")
        ax.set_title(f"Label: {y_train[i]}")
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig_samples)

    # Button to start training so it doesn't re-run on every click
    epochs = st.slider("Select number of training epochs", min_value=3, max_value=10, value=5)

    if st.button("Train & Evaluate CNN Model"):
        with st.spinner("Preprocessing data and training CNN... (takes ~1–2 mins on CPU)"):
            # 2. Preprocess Images (Normalize to [0, 1] and add channel dimension)
            x_train_norm = x_train.astype("float32") / 255.0
            x_test_norm = x_test.astype("float32") / 255.0
            x_train_norm = x_train_norm.reshape(-1, 28, 28, 1)
            x_test_norm = x_test_norm.reshape(-1, 28, 28, 1)

            # 3. Build CNN Model
            model = models.Sequential([
                layers.Input(shape=(28, 28, 1)),
                layers.Conv2D(32, (3, 3), activation="relu"),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(64, (3, 3), activation="relu"),
                layers.MaxPooling2D((2, 2)),
                layers.Flatten(),
                layers.Dense(64, activation="relu"),
                layers.Dense(10, activation="softmax")
            ])

            model.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )

            # Capture Model Summary for display/screenshot
            summary_lines = []
            model.summary(print_fn=lambda line: summary_lines.append(line))
            st.subheader("3. CNN Model Summary")
            st.code("\n".join(summary_lines))

            # Train Model
            history = model.fit(
                x_train_norm, y_train,
                epochs=epochs,
                batch_size=64,
                validation_split=0.2,
                verbose=0
            )

            # 4. Evaluate on Test Data
            test_loss, test_acc = model.evaluate(x_test_norm, y_test, verbose=0)

        st.success("Training Complete!")
        st.subheader("4. Test Performance")
        col1, col2 = st.columns(2)
        col1.metric("Test Accuracy", f"{test_acc * 100:.2f}%")
        col2.metric("Test Loss", f"{test_loss:.4f}")

        # 5. Plot Training & Validation Accuracy / Loss
        st.subheader("5. Training vs. Validation Accuracy & Loss")
        fig_hist, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(history.history["accuracy"], label="Train Accuracy", marker="o")
        ax1.plot(history.history["val_accuracy"], label="Val Accuracy", marker="o")
        ax1.set_title("Model Accuracy")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Accuracy")
        ax1.legend()
        ax1.grid(True)

        ax2.plot(history.history["loss"], label="Train Loss", marker="o")
        ax2.plot(history.history["val_loss"], label="Val Loss", marker="o")
        ax2.set_title("Model Loss")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        st.pyplot(fig_hist)

        # 6. Correct & Incorrect Predictions
        predictions = np.argmax(model.predict(x_test_norm, verbose=0), axis=1)
        correct_idx = np.where(predictions == y_test)[0]
        incorrect_idx = np.where(predictions != y_test)[0]

        st.subheader("6. Sample Correct Predictions")
        fig_corr, axes_c = plt.subplots(1, 5, figsize=(10, 2.5))
        for i, ax in enumerate(axes_c):
            idx = correct_idx[i]
            ax.imshow(x_test[idx], cmap="gray")
            ax.set_title(f"Act: {y_test[idx]} | Pred: {predictions[idx]}", color="green")
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig_corr)

        st.subheader("7. Sample Incorrect Predictions")
        num_inc = min(5, len(incorrect_idx))
        if num_inc > 0:
            fig_inc, axes_i = plt.subplots(1, num_inc, figsize=(10, 2.5))
            if num_inc == 1:
                axes_i = [axes_i]
            for i, ax in enumerate(axes_i):
                idx = incorrect_idx[i]
                ax.imshow(x_test[idx], cmap="gray")
                ax.set_title(f"Act: {y_test[idx]} | Pred: {predictions[idx]}", color="red")
                ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig_inc)
        else:
            st.write("No incorrect predictions found in the test set!")


# ==============================================================================
# PART B: STREAMLIT APPLICATION (STUDENT MARKS & GRADE CALCULATOR)
# ==============================================================================
def calculate_grade(percentage):
    if percentage >= 90:
        return "A+ (Outstanding)"
    elif percentage >= 80:
        return "A (Excellent)"
    elif percentage >= 70:
        return "B (Good)"
    elif percentage >= 60:
        return "C (Average)"
    elif percentage >= 40:
        return "D (Pass)"
    else:
        return "F (Fail)"


def run_streamlit_app():
    st.title("Part B: Student Marks & Grade Calculator")
    st.write(
        "Enter the student's name and marks (out of 100) for each subject to "
        "calculate total marks, overall percentage, letter grade, and pass/fail status."
    )

    # User Inputs
    student_name = st.text_input("Student Name", placeholder="e.g., P Rehan Khan")
    num_subjects = st.number_input("Number of Subjects", min_value=1, max_value=10, value=5, step=1)

    st.subheader("Enter Subject Marks (0 to 100)")
    marks_dict = {}
    cols = st.columns(2)
    for i in range(int(num_subjects)):
        with cols[i % 2]:
            mark = st.number_input(
                f"Subject {i + 1} Marks",
                value=75.0,
                step=1.0,
                key=f"sub_{i}"
            )
            marks_dict[f"Subject {i + 1}"] = mark

    if st.button("Calculate Result"):
        # Basic Invalid-Input Handling
        if not student_name.strip():
            st.error("Invalid Input: Please enter the student's name.")
            return

        invalid_subjects = [sub for sub, m in marks_dict.items() if m < 0 or m > 100]
        if invalid_subjects:
            st.error(
                f"Invalid Input: Marks must be between 0 and 100. "
                f"Please check: {', '.join(invalid_subjects)}."
            )
            return

        # Processing & Calculation
        total_marks = sum(marks_dict.values())
        max_marks = num_subjects * 100
        percentage = (total_marks / max_marks) * 100
        grade = calculate_grade(percentage)
        failed_subjects = [sub for sub, m in marks_dict.items() if m < 40]
        status = "PASS" if len(failed_subjects) == 0 else "FAIL"

        # Clear Output Display
        st.divider()
        st.subheader(f"Result Summary for {student_name}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Marks", f"{total_marks:.1f} / {max_marks}")
        c2.metric("Percentage", f"{percentage:.2f}%")
        c3.metric("Grade", grade.split()[0])
        c4.metric("Status", status)

        if status == "PASS":
            st.success(f"Congratulations {student_name}! You passed with {grade}.")
        else:
            st.warning(f"Status: FAIL. Below passing marks (< 40) in: {', '.join(failed_subjects)}.")

        st.subheader("Subject-Wise Marks Breakdown")
        st.bar_chart(marks_dict)


# ==============================================================================
# MAIN NAVIGATION
# ==============================================================================
def main():
    st.set_page_config(page_title="CNN & Streamlit Project", layout="wide")
    st.sidebar.title("Project Navigation")
    choice = st.sidebar.radio(
        "Select Part:",
        ["Part B: Student Marks Calculator", "Part A: MNIST CNN Classification"]
    )

    if choice == "Part B: Student Marks Calculator":
        run_streamlit_app()
    else:
        run_cnn_part()


if __name__ == "__main__":
    main()