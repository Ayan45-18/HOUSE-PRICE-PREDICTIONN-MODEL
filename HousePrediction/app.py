import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(page_title="House Price Prediction", layout="wide")

# ----------------------------
# TITLE
# ----------------------------
st.title("🏠 House Price Prediction App")

st.markdown("""
Welcome to the **House Price Prediction Web App** 📊  

This project demonstrates how **Machine Learning** can be used to estimate real estate prices based on various features such as:
- Number of bedrooms 🛏️  
- Living area 📐  
- Location-based attributes 🌍  
- House condition 🏡  

👉 The goal is to analyze patterns in housing data and understand how different factors affect price.
""")

# ----------------------------
# THEORY SECTION
# ----------------------------
st.markdown("## 📘 About the Project")

st.markdown("""
### 🔹 What is House Price Prediction?
House Price Prediction is a **regression problem** in Machine Learning where we try to predict continuous values (prices).

### 🔹 Why is it important?
- Helps buyers estimate fair prices 💰  
- Helps sellers set competitive rates 📈  
- Used in real estate analytics 🏢  

### 🔹 What is Linear Regression?
Linear Regression is a supervised learning algorithm that finds a relationship between input features and output.

👉 It tries to fit a straight line:
Price = m × Features + c

### 🔹 Workflow of this Project:
1. Data Collection 📥  
2. Data Cleaning 🧹  
3. Exploratory Data Analysis 📊  
4. Model Training 🤖  
5. Prediction 🔮  
""")

# ----------------------------
# LOAD DATA
# ----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data.csv")

df = load_data()

# ----------------------------
# SIDEBAR
# ----------------------------
st.sidebar.header("Navigation")
option = st.sidebar.radio("Go to:", ["Overview", "EDA"])

# ----------------------------
# OVERVIEW
# ----------------------------
if option == "Overview":
    st.subheader("📌 Dataset Overview")

    st.markdown("""
    This section provides a quick look at the dataset used for training the model.
    
    - Each row represents a house 🏠  
    - Each column represents a feature (like size, rooms, etc.)  
    """)

    st.write(df.head())

    st.markdown("### 📊 Statistical Summary")
    st.write(df.describe())

    st.info("Tip: Look at mean, min, and max values to understand the data distribution.")

# ----------------------------
# EDA
# ----------------------------
elif option == "EDA":
    st.subheader("📊 Exploratory Data Analysis")

    st.markdown("""
    Exploratory Data Analysis (EDA) helps us understand:
    - Distribution of data  
    - Relationship between features  
    - Patterns affecting house prices  
    """)

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 Feature Distribution")
        feature = st.selectbox("Select Feature", numeric_cols)
        fig, ax = plt.subplots()
        ax.hist(df[feature], bins=30)
        ax.set_title(f"{feature} Distribution")
        st.pyplot(fig)

    with col2:
        st.markdown("### 🔗 Feature vs Price")
        feature2 = st.selectbox("Compare with Price", numeric_cols)
        fig2, ax2 = plt.subplots()
        ax2.scatter(df[feature2], df['price'])
        ax2.set_xlabel(feature2)
        ax2.set_ylabel("Price")
        st.pyplot(fig2)

    st.success("Insight: Try different features to see which one affects price the most!")