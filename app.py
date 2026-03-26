
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="LuxeLoop Dashboard", layout="wide")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "Overview",
    "Descriptive Analytics",
    "Classification",
    "Regression",
    "Clustering",
    "Association Rules",
    "Recommendations"
])

st.title("LuxeLoop AI-Powered Business Dashboard")

file = st.file_uploader("Upload Dataset", type=["csv"])

if file:
    df = pd.read_csv(file)
    df = df.fillna(method='ffill')
    df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

    numeric_df = df.select_dtypes(include=np.number)

    if page == "Overview":
        st.header("Project Overview")
        st.metric("Total Customers", len(df))
        if 'Adoption Binary' in df.columns:
            st.metric("Adoption Rate", round(df['Adoption Binary'].mean()*100,2))

    elif page == "Descriptive Analytics":
        st.header("Descriptive Analytics")
        fig = px.histogram(df, x=numeric_df.columns[0])
        st.plotly_chart(fig, use_container_width=True)

        if len(numeric_df.columns) > 1:
            fig2 = px.scatter(df, x=numeric_df.columns[0], y=numeric_df.columns[1])
            st.plotly_chart(fig2, use_container_width=True)

    elif page == "Classification":
        st.header("Adoption Prediction")

        if 'Adoption Binary' in df.columns:
            X = numeric_df.drop(columns=['Adoption Binary'], errors='ignore')
            y = df['Adoption Binary']

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

            model = RandomForestClassifier()
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:,1]

            st.write("Accuracy:", accuracy_score(y_test, y_pred))
            st.write("Precision:", precision_score(y_test, y_pred))
            st.write("Recall:", recall_score(y_test, y_pred))
            st.write("F1 Score:", f1_score(y_test, y_pred))

            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC'))
            fig.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)
            fig.update_layout(title=f"ROC Curve (AUC={roc_auc:.2f})")
            st.plotly_chart(fig)

            importance = pd.Series(model.feature_importances_, index=X.columns)
            fig2 = px.bar(importance.sort_values(ascending=False))
            st.plotly_chart(fig2)

    elif page == "Regression":
        st.header("Spend Prediction")

        if 'Avg Spend INR' in df.columns:
            X = numeric_df.drop(columns=['Avg Spend INR'], errors='ignore')
            y = df['Avg Spend INR']

            model = LinearRegression()
            model.fit(X, y)

            preds = model.predict(X)

            fig = px.scatter(x=y, y=preds, labels={'x':'Actual','y':'Predicted'})
            st.plotly_chart(fig)

    elif page == "Clustering":
        st.header("Customer Segmentation")

        scaler = StandardScaler()
        scaled = scaler.fit_transform(numeric_df)

        kmeans = KMeans(n_clusters=3)
        clusters = kmeans.fit_predict(scaled)

        fig = px.scatter(x=scaled[:,0], y=scaled[:,1], color=clusters.astype(str))
        st.plotly_chart(fig)

    elif page == "Association Rules":
        st.header("Association Rules")

        cat = df.select_dtypes(include='object')
        if not cat.empty:
            basket = pd.get_dummies(cat)
            freq = apriori(basket, min_support=0.1, use_colnames=True)
            rules = association_rules(freq, metric="confidence", min_threshold=0.5)

            if not rules.empty:
                st.dataframe(rules[['antecedents','consequents','confidence','lift']])

    elif page == "Recommendations":
        st.header("Business Recommendations")
        st.write("Focus on high-income, high-trust customers")
        st.write("Promote authentication features")
        st.write("Target high probability users aggressively")
        st.write("Use bundles based on association rules")
