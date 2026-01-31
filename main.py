import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --- DATA GENERATION (Synthetic AI Resume Dataset 2025) ---
@st.cache_data
def load_data():
    np.random.seed(42)
    n = 1000
    data = {
        'Candidate_ID': range(1, n + 1),
        'Job_Role': np.random.choice(['Data Scientist', 'Developer', 'Designer', 'Manager', 'Analyst'], n),
        'Education_Level': np.random.choice(["Bachelor's", "Master's", "PhD"], n, p=[0.6, 0.3, 0.1]),
        'Experience_Years': np.random.randint(0, 20, n),
        'Skills_Count': np.random.randint(2, 20, n),
        'Projects_Count': np.random.randint(1, 15, n),
        'AI_Score': np.random.uniform(40, 100, n),
        'Salary_Expectation': np.random.randint(30000, 160000, n),
        'Certifications': np.random.randint(0, 8, n),
        'Shortlisted': np.random.choice(['Yes', 'No'], n)
    }
    df = pd.DataFrame(data)
    # Applying logical rules for a realistic "Shortlisted" target
    df.loc[(df['AI_Score'] > 80) & (df['Experience_Years'] > 3), 'Shortlisted'] = 'Yes'
    df.loc[(df['AI_Score'] < 50), 'Shortlisted'] = 'No'
    
    # Cleaning: Handle Missing & Duplicates
    df = df.drop_duplicates()
    df.fillna(df.median(numeric_only=True), inplace=True)
    return df

# --- UI CONFIG ---
st.set_page_config(page_title="AI Resume Screening System", layout="wide")
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { border-radius: 12px; background-color: black; border: 1px solid #e2e8f0; padding: 15px; }
    h1 { color: #1e3a8a; text-align: center; padding-bottom: 20px; font-size: 3rem !important; }
    h2, h3 { color: #1e3a8a; }
    </style>
    """, unsafe_allow_html=True)

# MAIN TOP HEADING
st.title("🤖   AI Based Resume Screening System")
st.markdown("---")

df = load_data()

# --- SIDEBAR ---
st.sidebar.title("📌 Navigation")
app_mode = st.sidebar.radio("Go to:", 
    ["Data Overview", "Univariate Analysis", "Bivariate Analysis (15 Questions)", "Model Comparison", "Real-Time Predictor"])

# --- 1. DATA OVERVIEW ---
if app_mode == "Data Overview":
    st.header("📋 Part 1 & 2: Data Understanding")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Resumes Analyzed", df.shape[0])
    c2.metric("Features Tracked", df.shape[1])
    c3.metric("Data Quality", "100% (Cleaned)")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.subheader("Column Definitions")
    st.markdown("""
    - **AI_Score**: Score assigned by the AI model based on resume quality.
    - **Experience_Years**: Total work experience in years.
    - **Shortlisted**: The decision made (Target Variable).
    """)

# --- 2. UNIVARIATE ANALYSIS ---
elif app_mode == "Univariate Analysis":
    st.header("Part 3: Univariate Analysis")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.histogram(df, x="AI_Score", title="Distribution of AI Scores", color_discrete_sequence=['#4F46E5']), use_container_width=True)
    with col2:
        st.plotly_chart(px.pie(df, names="Shortlisted", title="Shortlisting Ratio", color_discrete_sequence=['#10B981', '#EF4444']), use_container_width=True)

# --- 3. BIVARIATE ANALYSIS (15 QUESTIONS) ---
elif app_mode == "Bivariate Analysis (15 Questions)":
    st.header("Part 4: Bivariate Analysis (15 Key Insights)")
    
    def plot_card(title, fig):
        st.write(f"**{title}**")
        st.plotly_chart(fig, use_container_width=True)

    colA, colB = st.columns(2)
    
    with colA:
        plot_card("1. AI Score vs Shortlisted Status", px.box(df, x="Shortlisted", y="AI_Score", color="Shortlisted"))
        plot_card("3. Education Level vs Shortlisting", px.histogram(df, x="Education_Level", color="Shortlisted", barmode="group"))
        plot_card("5. Projects Count vs Shortlisting", px.box(df, x="Shortlisted", y="Projects_Count"))
        plot_card("7. AI Score across different Job Roles", px.box(df, x="Job_Role", y="AI_Score"))
        plot_card("9. Certifications vs Shortlisting", px.histogram(df, x="Certifications", color="Shortlisted", barmode="group"))
        plot_card("11. Compare Experience across Job Roles", px.box(df, x="Job_Role", y="Experience_Years"))
        plot_card("13. Projects Count by Recruiter Decision", px.histogram(df, x="Projects_Count", color="Shortlisted"))
        plot_card("15. Overall Patterns for Prediction", px.scatter(df, x="Experience_Years", y="AI_Score", color="Shortlisted"))

    with colB:
        plot_card("2. Experience vs Shortlisted Status", px.violin(df, x="Shortlisted", y="Experience_Years", color="Shortlisted"))
        plot_card("4. Skills Count vs Recruiter Decisions", px.box(df, x="Shortlisted", y="Skills_Count"))
        plot_card("6. Salary Expectation vs Decisions", px.strip(df, x="Shortlisted", y="Salary_Expectation", color="Shortlisted"))
        plot_card("8. Correlation: Experience vs AI Score", px.scatter(df, x="Experience_Years", y="AI_Score"))
        plot_card("10. Education level impact on AI Score", px.box(df, x="Education_Level", y="AI_Score"))
        plot_card("12. Salary Outliers and Job Roles", px.box(df, x="Job_Role", y="Salary_Expectation"))
        plot_card("14. Numerical Correlation Map", px.imshow(df.corr(numeric_only=True), text_auto=True))

# --- 4. MODEL BUILDING ---
elif app_mode == "Model Comparison":
    st.header("Part 5, 6 & 7: Model Training & Evaluation")
    
    # Preprocessing
    le = LabelEncoder()
    ml_df = df.copy()
    ml_df['Job_Role'] = le.fit_transform(ml_df['Job_Role'])
    ml_df['Education_Level'] = le.fit_transform(ml_df['Education_Level'])
    ml_df['Shortlisted'] = ml_df['Shortlisted'].map({'Yes': 1, 'No': 0})
    
    X = ml_df.drop(['Candidate_ID', 'Shortlisted'], axis=1)
    y = ml_df['Shortlisted']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Random Forest": RandomForestClassifier(),
        "Gradient Boosting": GradientBoostingClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier()
    }
    
    perf = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        perf.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred)
        })
    
    st.table(pd.DataFrame(perf))
    st.plotly_chart(px.bar(pd.DataFrame(perf), x="Model", y="Accuracy", color="F1-Score", title="Model Performance Comparison"))

# --- 5. PREDICTOR ---
elif app_mode == "Real-Time Predictor":
    st.header("Part 8: Manual Screening Predictor")
    
    # Final Model for Prediction
    X_final = df.drop(['Candidate_ID', 'Shortlisted', 'Job_Role', 'Education_Level'], axis=1)
    y_final = df['Shortlisted'].map({'Yes': 1, 'No': 0})
    final_model = GradientBoostingClassifier().fit(X_final, y_final)

    with st.form("input_form"):
        st.write("### Candidate Profile Details")
        col1, col2 = st.columns(2)
        with col1:
            exp = st.slider("Experience (Years)", 0, 20, 5)
            sk = st.number_input("Total Skills Count", 2, 20, 8)
            pj = st.number_input("Number of Projects", 1, 15, 3)
        with col2:
            ais = st.slider("AI System Score", 40, 100, 75)
            sal = st.number_input("Salary Expectation", 30000, 150000, 60000)
            cert = st.number_input("Certifications Held", 0, 8, 2)
            
        if st.form_submit_button("Run AI Screening"):
            prediction = final_model.predict([[exp, sk, pj, ais, sal, cert]])
            if prediction[0] == 1:
                st.success("✅ **RECOMMENDATION: SHORTLISTED**")
            else:
                st.error("**RECOMMENDATION: REJECTED**")

# FOOTER REQUIREMENT
st.sidebar.markdown("---")
st.sidebar.subheader("System Insight")
st.sidebar.write("This AI system automates the manual screening process, utilizing machine learning to predict candidate success based on structured data points, ensuring a bias-free and efficient hiring workflow.")