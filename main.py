import sys
import os
import time

# Add src to path to ensure imports work from root
sys.path.append(os.path.join(os.getcwd(), 'src'))

from src.data_preprocessing import load_and_synthesize_data, preprocess_data
from src.model_training import train_models, save_model
from src.evaluation import evaluate_model, plot_results
from src.predict_salary import load_saved_model, predict_salary, get_user_input

def main():
    print("==================================================")
    print("   DevValueAI - Developer Salary Prediction System")
    print("==================================================\n")
    
    # 1. Data Prep
    print("[1/5] Loading and Preprocessing Data...")
    df = load_and_synthesize_data('data/developer_salary_data.csv')
    if df is None:
        return
    
    X_train, X_test, y_train, y_test, scaler, le_edu, le_comp = preprocess_data(df)
    print(f"      - Data Synthesized. Shape: {df.shape}")
    print(f"      - Training Set: {X_train.shape[0]} samples")
    print(f"      - Testing Set: {X_test.shape[0]} samples\n")
    
    # 2. Model Training
    print("[2/5] Training Regression Models...")
    best_model, best_name, _ = train_models(X_train, X_test, y_train, y_test)
    print(f"      - Best Model Selected: {best_name}\n")
    
    # 3. Model Saving
    print("[3/5] Saving Model Artifacts...")
    save_model(best_model, scaler, le_edu, le_comp)
    print("\n")
    
    # 4. Evaluation
    print("[4/5] Evaluating Model Performance...")
    y_pred = evaluate_model(best_model, X_test, y_test)
    
    # Note: We skip plotting in the automated run to avoid blocking execution, 
    # but the function `plot_results` is available for manual inspection.
    # plot_results(y_test, y_pred) 
    
    # 5. Prediction Demo
    print("[5/5] Launching Prediction Demo...")
    model_data = load_saved_model()
    
    # Auto-demo with sample data first to show it works
    sample_inputs = [
        {
            'Years_of_Experience': 2, 'Skills_Count': 5, 'Projects_Completed': 8,
            'Hours_Coding_Per_Day': 5.0, 'AI_Tools_Usage_Hours': 1.0, 
            'Education_Level': 'Bachelor', 'Company_Size': 'Small'
        },
        {
            'Years_of_Experience': 10, 'Skills_Count': 15, 'Projects_Completed': 40,
            'Hours_Coding_Per_Day': 8.0, 'AI_Tools_Usage_Hours': 5.0, 
            'Education_Level': 'Master', 'Company_Size': 'Large'
        }
    ]
    
    for i, inp in enumerate(sample_inputs):
        prediction = predict_salary(inp, model_data)
        print(f"\n--- Auto-Demo Case {i+1} ---")
        print(f"Input: Exp={inp['Years_of_Experience']}, Skills={inp['Skills_Count']}, Edu={inp['Education_Level']}, Co={inp['Company_Size']}")
        print(f"Estimated Salary: ₹{prediction:,.0f} per year")
    
    print("\n\n(To run interactive mode, execute 'python src/predict_salary.py' or uncomment interactive block in main.py)")
    
    # Interactive Block (Default commented out for automated verification flow, or enabled if user wants)
    # while True:
    #     user_vals = get_user_input()
    #     if user_vals:
    #         pred = predict_salary(user_vals, model_data)
    #         print(f"\n>>> ESTIMATED SALARY: ₹{pred:,.0f} per year <<<\n")
    #         if input("Try another? (y/n): ").lower() != 'y':
    #             break
    #     else:
    #         break

if __name__ == "__main__":
    main()
