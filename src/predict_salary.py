import joblib
import pandas as pd
import numpy as np

def load_saved_model(filepath='models/salary_model.pkl'):
    """Load the model and processors from disk."""
    try:
        data = joblib.load(filepath)
        return data
    except FileNotFoundError:
        print(f"Error: Model file not found at {filepath}")
        return None

def predict_salary(user_input, model_data):
    """
    Predicts salary based on user input dictionary.
    
    Expected Input Dictionary Keys:
    - Years_of_Experience (int)
    - Skills_Count (int)
    - Projects_Completed (int)
    - Hours_Coding_Per_Day (float)
    - AI_Tools_Usage_Hours (float)
    - Education_Level (str: Diploma, Bachelor, Master, PhD)
    - Company_Size (str: Small, Medium, Large)
    """
    model = model_data['model']
    scaler = model_data['scaler']
    le_edu = model_data['le_education']
    le_comp = model_data['le_company']
    
    # Create DataFrame from input
    input_df = pd.DataFrame([user_input])
    
    # Encode Categories
    # Handle unknown categories gracefully (fallback to mode or error?)
    # For now, assume valid input or try/except
    try:
        input_df['Education_Encoded'] = le_edu.transform(input_df['Education_Level'])
    except ValueError:
        # Fallback for unknown education, e.g., 'Bachelor'
        print(f"Warning: Unknown Education Level '{user_input['Education_Level']}', defaulting to Bachelor.")
        input_df['Education_Encoded'] = le_edu.transform(['Bachelor'])

    try:
        input_df['Company_Encoded'] = le_comp.transform(input_df['Company_Size'])
    except ValueError:
        print(f"Warning: Unknown Company Size '{user_input['Company_Size']}', defaulting to Medium.")
        input_df['Company_Encoded'] = le_comp.transform(['Medium'])
    
    # Select feature columns in correct order
    features = [
        'Years_of_Experience', 'Skills_Count', 'Projects_Completed',
        'Hours_Coding_Per_Day', 'AI_Tools_Usage_Hours', 
        'Education_Encoded', 'Company_Encoded'
    ]
    
    X_input = input_df[features]
    
    # Scale
    X_scaled = scaler.transform(X_input)
    
    # Predict
    predicted_salary = model.predict(X_scaled)[0]
    
    return predicted_salary

def get_user_input():
    """console-based user input helper"""
    print("\n--- ENTER DEVELOPER DETAILS ---")
    try:
        exp = int(input("Years of Experience (e.g., 5): "))
        skills = int(input("Number of Skills (e.g., 10): "))
        projects = int(input("Projects Completed (e.g., 20): "))
        hours = float(input("Hours Coding Per Day (e.g., 6.5): "))
        ai_hours = float(input("AI Tools Usage Hours (e.g., 2.0): "))
        
        print("Education Levels: Diploma, Bachelor, Master, PhD")
        edu = input("Education Level: ").strip()
        
        print("Company Sizes: Small, Medium, Large")
        comp = input("Company Size: ").strip()
        
        return {
            'Years_of_Experience': exp, 
            'Skills_Count': skills, 
            'Projects_Completed': projects,
            'Hours_Coding_Per_Day': hours, 
            'AI_Tools_Usage_Hours': ai_hours, 
            'Education_Level': edu, 
            'Company_Size': comp
        }
    except ValueError:
        print("Invalid input format.")
        return None

if __name__ == "__main__":
    # Test
    model_data = load_saved_model()
    if model_data:
        # Dummy test
        sample = {
            'Years_of_Experience': 5, 
            'Skills_Count': 10, 
            'Projects_Completed': 15,
            'Hours_Coding_Per_Day': 6, 
            'AI_Tools_Usage_Hours': 2, 
            'Education_Level': 'Bachelor', 
            'Company_Size': 'Medium'
        }
        res = predict_salary(sample, model_data)
        print(f"Predicted: {res}")
