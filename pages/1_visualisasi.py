import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Visualisasi Data",
    page_icon="📊"
)

st.title("📊 Ecommerce Customer Analysis")

df = pd.read_csv("data/Ecommerce_Customers.csv")

# ==========================
# Dataset Preview
# ==========================

st.subheader("Dataset Preview")

st.dataframe(df.head())

# ==========================
# Descriptive Statistics
# ==========================

st.subheader("Descriptive Statistics")

st.dataframe(df.describe())

# ==========================
# Correlation Heatmap
# ==========================

st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(8,5))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='Blues',
    ax=ax
)

st.pyplot(fig)

# ==========================
# Membership vs Spending
# ==========================

st.subheader(
    "Average Spending by Membership Group"
)

df['Membership_Group'] = pd.qcut(
    df['Length of Membership'],
    q=4,
    labels=[
        'New',
        'Developing',
        'Loyal',
        'VIP'
    ]
)

membership_spending = (
    df.groupby(
        'Membership_Group'
    )['Yearly Amount Spent']
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(8,5))

sns.barplot(
    data=membership_spending,
    x='Membership_Group',
    y='Yearly Amount Spent',
    ax=ax
)

st.pyplot(fig)

# ==========================
# App Usage vs Spending
# ==========================

st.subheader(
    "App Usage vs Spending"
)

df['App_Web_Ratio'] = (
    df['Time on App']
    /
    df['Time on Website']
)

fig, ax = plt.subplots(figsize=(8,5))

sns.scatterplot(
    data=df,
    x='App_Web_Ratio',
    y='Yearly Amount Spent',
    ax=ax
)

st.pyplot(fig)

# ==========================
# Insight
# ==========================

st.subheader("Business Insight")

st.success("""
• Pelanggan dengan masa keanggotaan lebih lama cenderung memiliki pengeluaran lebih tinggi.

• Aktivitas pada aplikasi memiliki hubungan positif terhadap total pengeluaran pelanggan.

• Loyalitas pelanggan dan penggunaan aplikasi merupakan faktor penting dalam meningkatkan revenue.
""")