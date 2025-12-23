import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Set random seed for reproducibility
np.random.seed(42)

def load_and_synthesize_data(filepath):
    """
    Loads the original dataset and synthesizes missing features required for the salary prediction model.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None

    # --- Feature Synthesis ---
    # We need: Years_of_Experience, Skills_Count, Projects_Completed, 
    #          Hours_Coding_Per_Day, AI_Tools_Usage_Hours, Education_Level, Company_Size
    
    # 1. Years_of_Experience (1 to 20)
    # improved by high Task_Success_Rate and low Bugs_Fixed (efficiency)
    # We'll use a base random + correlation with Task_Success_Rate
    df['Years_of_Experience'] = np.random.randint(1, 15, size=len(df)) + (df['Task_Success_Rate'] // 20)
    df['Years_of_Experience'] = df['Years_of_Experience'].clip(1, 25)

    # 2. Skills_Count (3 to 20)
    # Correlated slightly with Lines_of_Code?
    df['Skills_Count'] = np.random.randint(3, 15, size=len(df)) + (df['Lines_of_Code'] // 100)
    df['Skills_Count'] = df['Skills_Count'].clip(3, 30)

    # 3. Projects_Completed (5 to 100)
    df['Projects_Completed'] = np.random.randint(5, 50, size=len(df)) + (df['Years_of_Experience'] * 2)

    # 4. Hours_Coding_Per_Day (Use existing Hours_Coding if available, else synthesize)
    if 'Hours_Coding' in df.columns:
        df.rename(columns={'Hours_Coding': 'Hours_Coding_Per_Day'}, inplace=True)
    else:
        df['Hours_Coding_Per_Day'] = np.random.uniform(2, 12, size=len(df)).round(1)

    # 5. AI_Tools_Usage_Hours (Use existing AI_Usage_Hours if available)
    if 'AI_Usage_Hours' in df.columns:
        df.rename(columns={'AI_Usage_Hours': 'AI_Tools_Usage_Hours'}, inplace=True)
    else:
        df['AI_Tools_Usage_Hours'] = np.random.uniform(0, 8, size=len(df)).round(1)

    # 6. Education_Level: Diploma < Bachelor < Master < PhD
    education_opts = ['Diploma', 'Bachelor', 'Master', 'PhD']
    # Probabilities: 10% Diploma, 50% Bachelor, 30% Master, 10% PhD
    df['Education_Level'] = np.random.choice(education_opts, size=len(df), p=[0.1, 0.5, 0.3, 0.1])
    
    # Map to numeric for salary calculation, but keep categorical for encoding later/display
    edu_map = {'Diploma': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}
    df['Education_Score'] = df['Education_Level'].map(edu_map)

    # 7. Company_Size: Small, Medium, Large
    company_opts = ['Small', 'Medium', 'Large']
    df['Company_Size'] = np.random.choice(company_opts, size=len(df), p=[0.3, 0.4, 0.3])
    
    comp_map = {'Small': 1, 'Medium': 2, 'Large': 3}
    df['Company_Score'] = df['Company_Size'].map(comp_map)

    # --- Salary Derivation ---
    # Formula:
    # Base = 300,000
    # + (Experience * 150,000)
    # + (Skills_Count * 30,000)
    # + (Projects_Completed * 10,000)
    # + (Education_Score * 100,000)
    # + (Company_Score * 150,000)
    # + (Task_Success_Rate * 5,000) - Performance Bonus
    # + Noise (Random factor)
    
    base_salary = 300000
    df['Derivation_Debug'] = (
        base_salary +
        (df['Years_of_Experience'] * 150000) +
        (df['Skills_Count'] * 30000) +
        (df['Projects_Completed'] * 10000) +
        (df['Education_Score'] * 100000) +
        (df['Company_Score'] * 150000) +
        (df.get('Task_Success_Rate', 50) * 5000)
    )
    
    # Add random noise (±10%) to make it realistic
    noise = np.random.normal(0, 0.1, size=len(df))
    df['Annual_Salary'] = df['Derivation_Debug'] * (1 + noise)
    df['Annual_Salary'] = df['Annual_Salary'].round(-3) # Round to nearest thousand

    # Drop temporary scoring columns
    df.drop(columns=['Education_Score', 'Company_Score', 'Derivation_Debug'], inplace=True, errors='ignore')

    return df

def preprocess_data(df):
    """
    Encodes categorical features, scales numeric features, and splits into train/test.
    Returns: X_train, X_test, y_train, y_test, scaler, le_education, le_company
    """
    
    # 1. Encoding
    # Education Level (Ordinal)
    edu_order = ['Diploma', 'Bachelor', 'Master', 'PhD']
    le_education = LabelEncoder()
    le_education.fit(edu_order)
    df['Education_Encoded'] = df['Education_Level'].apply(lambda x: edu_order.index(x))

    # Company Size (Ordinal for simplicity or OneHot - Prompt said Encoded)
    # Small < Medium < Large
    comp_order = ['Small', 'Medium', 'Large']
    le_company = LabelEncoder()
    le_company.fit(comp_order)
    df['Company_Encoded'] = df['Company_Size'].apply(lambda x: comp_order.index(x))

    # Features and Target
    features = [
        'Years_of_Experience', 'Skills_Count', 'Projects_Completed',
        'Hours_Coding_Per_Day', 'AI_Tools_Usage_Hours', 
        'Education_Encoded', 'Company_Encoded'
    ]
    target = 'Annual_Salary'
    
    X = df[features]
    y = df[target]

    # 2. Splitting (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Return everything needed for training and inference
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, le_education, le_company

if __name__ == "__main__":
    # Test the module
    data_path = 'data/developer_salary_data.csv'
    df = load_and_synthesize_data(data_path)
    if df is not None:
        print("Data Synthesized Successfully")
        print(df[['Years_of_Experience', 'Annual_Salary', 'Education_Level']].head())
        
        X_train, X_test, y_train, y_test, _, _, _ = preprocess_data(df)
        print(f"Train Clean Shape: {X_train.shape}")
        print(f"Test Clean Shape: {X_test.shape}")
