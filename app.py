import pickle
import pandas as pd
import numpy as np
import gradio as gr


with open('loan_status_prediction.pkl', 'rb') as file:
    model = pickle.load(file)


def predict(Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, 
            LoanAmount, Loan_Amount_Term, Credit_History ,Property_Area):
    input_df = pd.DataFrame(
        [[
            Gender, Married, Dependents, Education, Self_Employed, 
            ApplicantIncome, CoapplicantIncome, LoanAmount, 
            Loan_Amount_Term, Credit_History ,Property_Area

        ]],
        columns=[
            'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'ApplicantIncome', 'CoapplicantIncome', 
            'LoanAmount', 'Loan_Amount_Term', 'Credit_History' ,'Property_Area'
        ]
    )

    prediction = model.predict(input_df)[0]
    if prediction == 'Y':
        prediction = "Approved"
    else:
        prediction = "Not Approved"
    return f"Predicted Loan Status: {prediction}"


inputs = [
    gr.Radio(["Male", "Female"], label="Gender"),
    gr.Radio(["Yes", "No"], label="Married"),
    gr.Slider(0, 4, step=1, label="Number of Dependents"),
    # gr.Dropdown(["0", "1", "2", "3+"], label="Dependents"),
    gr.Radio(["Graduate", "Not Graduate"], label="Education"),
    gr.Radio(["Yes", "No"], label="Self Employed"),
    gr.Number(label="Applicant Income"),
    gr.Number(label="Coapplicant Income"),
    gr.Number(label="Loan Amount"),
    gr.Number(label="Loan Amount Term"),
    gr.Radio([1.0, 0.0], label="Credit History"),
    gr.Dropdown(["Urban", "Semiurban", "Rural"], label="Property Area"),
]

app = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs="text",
    title="Loan Status Prediction",
    description="Predict Loan Status based on applicant information."
)

app.launch()