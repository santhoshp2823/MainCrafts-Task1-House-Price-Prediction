
import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Image, Table, TableStyle, PageBreak
)

os.makedirs("reports", exist_ok=True)

pdf = SimpleDocTemplate(
    "reports/Task1_Report.pdf",
    pagesize=A4,
    rightMargin=40,
    leftMargin=40,
    topMargin=40,
    bottomMargin=40
)

styles = getSampleStyleSheet()
story = []

title = ParagraphStyle(
    "MainTitle",
    parent=styles["Title"],
    textColor=colors.darkblue,
    fontSize=20,
    spaceAfter=15
)

heading = ParagraphStyle(
    "HeadingCustom",
    parent=styles["Heading2"],
    textColor=colors.darkblue,
    spaceBefore=12,
    spaceAfter=6
)

def add_heading(text):
    story.append(Paragraph(text, heading))

def add_text(text):
    story.append(Paragraph(text, styles["BodyText"]))
    story.append(Spacer(1, 8))

def add_graph(path, width=6.0*inch):
    if os.path.exists(path):
        img = Image(path)
        img.drawWidth = width
        img.drawHeight = width * img.imageHeight / img.imageWidth
        story.append(img)
        story.append(Spacer(1, 10))

# TITLE
story.append(Paragraph(
    "HOUSE PRICE PREDICTION USING LINEAR REGRESSION",
    title
))
story.append(Paragraph(
    "MainCrafts AI &amp; ML Internship - Task 1",
    styles["Heading2"]
))
story.append(Spacer(1, 15))

add_heading("1. Introduction")
add_text(
    "This project develops a Machine Learning model to predict "
    "house prices using the Linear Regression algorithm. "
    "The California Housing dataset is used to train and evaluate "
    "the model."
)

add_heading("2. Project Objectives")
add_text(
    "The main objectives are to understand housing data, perform "
    "Exploratory Data Analysis, preprocess the dataset, train a "
    "Linear Regression model, evaluate its performance and predict "
    "house prices using new input values."
)

add_heading("3. Dataset Description")
add_text(
    "The California Housing dataset contains 20,640 records and "
    "8 input features. The features include median income, house age, "
    "average rooms, average bedrooms, population, average occupancy, "
    "latitude and longitude. The target variable is house price, "
    "measured in units of 100,000 US dollars."
)

add_heading("4. Data Preprocessing")
add_text(
    "The dataset was checked for missing values and duplicate records. "
    "No missing values or duplicate records were found. The data was "
    "divided into 80 percent training data and 20 percent testing data "
    "using train_test_split with random_state=42."
)

add_heading("5. Exploratory Data Analysis")
add_text(
    "Histograms were generated to understand feature distributions. "
    "A correlation heatmap was created to examine relationships "
    "between the dataset features."
)
add_graph("graphs/histograms.png")
add_graph("graphs/correlation_heatmap.png")

story.append(PageBreak())

add_heading("6. Model Development")
add_text(
    "A Linear Regression model from the Scikit-learn library was "
    "trained using the training dataset. The trained model was saved "
    "as house_price_model.pkl using Joblib for later use."
)

add_heading("7. Model Evaluation")
add_text(
    "The model was evaluated using Mean Absolute Error (MAE), "
    "Mean Squared Error (MSE), Root Mean Squared Error (RMSE) "
    "and the R-squared score."
)

data = [
    ["Evaluation Metric", "Obtained Result"],
    ["Mean Absolute Error (MAE)", "0.5332"],
    ["Mean Squared Error (MSE)", "0.5559"],
    ["Root Mean Squared Error (RMSE)", "0.7456"],
    ["R-squared Score", "0.5758"]
]

table = Table(data, colWidths=[260, 180])
table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 8),
    ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke)
]))
story.append(table)
story.append(Spacer(1, 15))

add_text(
    "The R-squared score of 0.5758 indicates that the model explains "
    "approximately 57.58 percent of the variation in the test dataset."
)

add_heading("8. Actual vs Predicted and Residual Analysis")
add_text(
    "The actual versus predicted graph compares real target values "
    "with model predictions. The residual plot helps examine the "
    "prediction errors."
)
add_graph("graphs/actual_vs_predicted.png")
add_graph("graphs/residual_plot.png")

add_heading("9. Prediction Testing")
add_text(
    "The saved model was loaded using Joblib and tested with new "
    "house feature values. One sample test produced a predicted "
    "price of $241,895.62. This is an illustrative model output, "
    "not a verified property valuation."
)

add_heading("10. Conclusion")
add_text(
    "The project demonstrates the complete basic Machine Learning "
    "workflow, including data analysis, preprocessing, model training, "
    "evaluation, visualization and prediction. The Linear Regression "
    "model achieved an R-squared score of 0.5758. Future improvements "
    "may include feature engineering, testing other regression "
    "algorithms and hyperparameter tuning."
)

add_heading("11. Tools and Technologies")
add_text(
    "Python 3.11, Pandas, NumPy, Scikit-learn, Matplotlib, "
    "Seaborn, Joblib and ReportLab."
)

pdf.build(story)

print("PDF REPORT CREATED SUCCESSFULLY!")
print("Location: reports/Task1_Report.pdf")
