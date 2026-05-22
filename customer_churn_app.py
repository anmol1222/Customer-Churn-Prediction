import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder

#now load the file
model= pickle.load(open("modell.pkl",'rb'))
accuracy_score=pickle.load(open("accuracy_sco.pkl",'rb'))

churn_val={0:'Not used the Subscription',1:'Used the Subscription'}

import streamlit as st
import time
#now we add the progress bar in app for better look

progress=st.progress(0)
for i in range(100):
    time.sleep(0.02)
    progress.progress(i+1)

st.title(":rainbow[The Churn Predictor]")    

age=st.number_input('Enter the Age of client',min_value=1,max_value=100)

tenure=st.number_input("Enter the tenure",min_value=1,max_value=100)

mon_charges=st.number_input("Enter the monthly charges",step=2)
total_charges=st.number_input("Enter the total charges",step=2)

contract_typ=st.radio("Select the type",['Month-to-month','one year','two year'])
int_ser=st.radio("Select the type",['DSL','No','Fiber optic'])

#this is reverse encoding
cont_map={'Month-to-month':0,'one year':1,'two year':2}
int_map={'DSL':0,'No':1,'Fiber optic':2}

cont_en=cont_map[contract_typ]
int_en=int_map[int_ser]

if st.button('Predict'):
    with st.spinner("predicting..."):
        features=np.array([[age,tenure,mon_charges,total_charges,cont_en,int_en]])
        prediction=model.predict(features)[0]
        result_text=churn_val[prediction]

    st.success(f"Prediction of Placement: {result_text}")    
    st.write(f"Model Accuracy: {accuracy_score *100:.2f} %")
    if prediction==1:
        st.balloons()
    else:
        st.snow()
            