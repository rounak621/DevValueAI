# DevValueAI - AI Developer Salary Prediction

**DevValueAI** is a machine learning regression system capable of predicting the estimated annual salary of an AI developer based on their experience, skills, and other professional metrics.

## 🎯 Features
- **Data Synthesis**: Generates realistic profile data (Experience, Company Size, etc.) from base performance metrics.
- **Machine Learning**: Uses Random Forest Regression to predict salaries.
- **Interactive Demo**: Predicts salary based on user inputs.

## 📂 Project Structure
```
DevValueAI/
├── data/
│   └── developer_salary_data.csv  # Base dataset
├── notebook/
│   └── exploration.ipynb          # EDA Notebook
├── src/
│   ├── data_preprocessing.py      # Data loading & synthesis
│   ├── model_training.py          # Model training logic
│   ├── evaluation.py              # Evaluation metrics
│   └── predict_salary.py          # Prediction logic
├── models/
│   └── salary_model.pkl           # Trained model artifact
├── main.py                        # Main execution script
└── README.md
```

## 🚀 How to Run

1. **Install Dependencies**:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn joblib
   ```

2. **Run Main Pipeline**:
   Wrapper script that loads data, trains the model, evaluates it, and runs a demo.
   ```bash
   python main.py
   ```

3. **Run Interactive Web App**:
   Starts the Streamlit UI.
   ```bash
   pip install streamlit
   streamlit run app.py
   ```

4. **Run with Docker** (Optional):
   ```bash
   docker build -t devvalueai .
   docker run -p 8501:8501 devvalueai
   ```

5. **Explore Data**:
   Open `notebook/exploration.ipynb` in Jupyter/VSCode.

## 📊 Metrics
The model typically achieves:
- **R² Score**: > 0.95 (Result of synthetic correlation)
- **MAE**: ~₹1.5 Lakhs

## 🔮 Usage Example
```python
from src.predict_salary import load_saved_model, predict_salary

model_data = load_saved_model()
profile = {
    'Years_of_Experience': 5,
    'Skills_Count': 12,
    'Projects_Completed': 10,
    'Hours_Coding_Per_Day': 6,
    'AI_Tools_Usage_Hours': 2,
    'Education_Level': 'Bachelor',
    'Company_Size': 'Medium'
}
salary = predict_salary(profile, model_data)
print(f"Estimated Salary: ₹{salary:,.2f}")
```
