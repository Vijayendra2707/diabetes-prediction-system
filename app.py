import streamlit as st
import pickle
import numpy as np

with open("model/diabetes_model.pkl", "rb") as f:
    model,scalar = pickle.load(f)

st.set_page_config(page_title="Predictor",page_icon="+_+")
st.title("Health Predictor")
st.subheader("Enter following details:")
preg = st.number_input("Enter number of pregnencies = ",0,6)
glu = st.number_input("Enter glucose level = ",50,200,100)
bp = st.number_input("Enter blood pressure =",0,100,50)
skint = st.number_input("Enter thickness of skin = ",0,50,25)
insulin = st.number_input("Enter insuin level =",0,900,80)
bmi = st.number_input("Enter your bmi ratio = ",0,70,25)
age = st.number_input("Enter age =",0,120,20)
if(st.button("Predict")):
    input_arr = np.array([[preg,glu,bp,skint,insulin,bmi,age]])
    scalar_input = scalar.transform(input_arr)
    prediction = model.predict(scalar_input)[0]
    if prediction==1:
        st.error("Diabetes Detected")
    else:
        st.success("Free from diabetes")