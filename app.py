import streamlit as st
import sys
import os

# Add the current directory to Python path to ensure imports work correctly
sys.path.append(os.getcwd())

from src.predict_salary import load_saved_model, predict_salary

# --- Page Configuration ---
st.set_page_config(
    page_title="DevValueAI - Salary Predictor",
    page_icon="💰",
    layout="centered"
)

# --- Header ---
st.title("💰 AI Developer Salary Predictor")
st.markdown("Enter your professional details below to get an estimated annual salary prediction.")
st.markdown("---")

# --- Load Model ---
# Load model only once using Streamlit cache to improve performance
@st.cache_resource
def load_model_artifact():
    return load_saved_model('models/salary_model.pkl')

model_data = load_model_artifact()

if model_data is None:
    st.error("Error: Could not load the trained model. Please ensure 'models/salary_model.pkl' exists.")
    st.stop()

# --- Input Form ---
with st.form("prediction_form"):
    st.header("Disclose Your Stats")
    
    col1, col2 = st.columns(2)
    
    with col1:
        years_exp = st.slider("Years of Experience", min_value=0, max_value=25, value=5, help="Total years of professional development experience.")
        skills_count = st.slider("Skills Count", min_value=1, max_value=50, value=10, help="Number of technical skills/languages you are proficient in.")
        projects = st.slider("Projects Completed", min_value=0, max_value=100, value=15)
        
    with col2:
        hours_coding = st.slider("Hours Coding per Day", min_value=0.0, max_value=24.0, value=6.0, step=0.5)
        ai_hours = st.slider("AI Tools Usage (Hours/Day)", min_value=0.0, max_value=12.0, value=2.0, step=0.5, help="Time spent using AI coding assistants.")
    
    st.subheader("Profile Details")
    col3, col4 = st.columns(2)
    
    with col3:
        education = st.selectbox("Education Level", options=["Diploma", "Bachelor", "Master", "PhD"], index=1)
        
    with col4:
        company_size = st.selectbox("Company Size", options=["Small", "Medium", "Large"], index=1)
        
    submitted = st.form_submit_button("Predict Salary 🚀", type="primary")

# --- Prediction Logic ---
if submitted:
    # Prepare input dictionary (Exact same format as src/predict_salary.py)
    user_input = {
        'Years_of_Experience': years_exp,
        'Skills_Count': skills_count,
        'Projects_Completed': projects,
        'Hours_Coding_Per_Day': hours_coding,
        'AI_Tools_Usage_Hours': ai_hours,
        'Education_Level': education,
        'Company_Size': company_size
    }
    
    try:
        # Perform prediction
        predicted_salary = predict_salary(user_input, model_data)
        
        # Display Result
        st.markdown("---")
        st.success("✅ Prediction Complete!")
        st.metric(label="Estimated Annual Salary", value=f"₹ {predicted_salary:,.0f}")
        st.caption("*This is an ML-generated estimate based on synthetic data.*")
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

# --- Footer ---
st.markdown("---")
st.markdown("Built with ❤️ using [Streamlit](https://streamlit.io)")
