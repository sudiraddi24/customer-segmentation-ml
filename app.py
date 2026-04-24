import streamlit as st
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Title
st.title("Customer Segmentation App")

# Load dataset
df_encode = pd.read_csv("Mall_Customers.csv")

# Select required features
data = df_encode[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# Train model
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X_scaled)

# Inputs
age = st.number_input("Enter Age")
income = st.number_input("Annual Income (k$)")
spending = st.number_input("Spending Score (1-100)")

# Predict
if st.button("Predict"):
    input_data = np.array([[income, spending]])
    input_scaled = scaler.transform(input_data)
    cluster = kmeans.predict(input_scaled)[0]

    # Label mapping
    labels = {
        0: "Budget Customer",
        1: "Premium Customer",
        2: "Impulse Buyer",
        3: "Careful Spender",
        4: "Average Customer"
    }

    st.write(f"Cluster: {cluster}")
    st.write(f"Customer Type: {labels.get(cluster)}")