import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

def train_models(X_train, X_test, y_train, y_test):
    """
    Trains Linear Regression and Random Forest models.
    Returns: Best Model, Best Model Name, Dictionary of metrics
    """
    results = {}
    
    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    r2_lr = r2_score(y_test, y_pred_lr)
    results['LinearRegression'] = {'model': lr, 'r2': r2_lr, 'mae': mean_absolute_error(y_test, y_pred_lr)}
    
    # 2. Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    r2_rf = r2_score(y_test, y_pred_rf)
    results['RandomForest'] = {'model': rf, 'r2': r2_rf, 'mae': mean_absolute_error(y_test, y_pred_rf)}
    
    # Select Best Model
    if results['RandomForest']['r2'] > results['LinearRegression']['r2']:
        best_name = 'RandomForest'
        best_model = results['RandomForest']['model']
    else:
        best_name = 'LinearRegression'
        best_model = results['LinearRegression']['model']
        
    print(f"Model Comparison:")
    print(f"Linear Regression R2: {r2_lr:.4f}")
    print(f"Random Forest R2: {r2_rf:.4f}")
    print(f"Best Model Selected: {best_name}")
    
    return best_model, best_name, results

def save_model(model, scaler, le_education, le_company, filepath='models/salary_model.pkl'):
    """
    Saves the best model and necessary processors (scaler, encoders).
    """
    data = {
        'model': model,
        'scaler': scaler,
        'le_education': le_education,
        'le_company': le_company
    }
    joblib.dump(data, filepath)
    print(f"Model saved to {filepath}")

if __name__ == "__main__":
    from data_preprocessing import load_and_synthesize_data, preprocess_data
    
    df = load_and_synthesize_data('data/developer_salary_data.csv')
    X_train, X_test, y_train, y_test, scaler, le_edu, le_comp = preprocess_data(df)
    
    best_model, name, _ = train_models(X_train, X_test, y_train, y_test)
    save_model(best_model, scaler, le_edu, le_comp)
