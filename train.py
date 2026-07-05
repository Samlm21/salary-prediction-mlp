import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------
DATA_PATH = "salary_data.csv"
MODEL_SAVE_PATH = "salary_mlp_model.pth"
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# ---------------------------------------------------------
# 2. Data Loading and Synthetic Data Generation
# ---------------------------------------------------------
def load_or_generate_data():
    """
    Loads data from CSV. If it doesn't exist, generates a synthetic employee dataset.
    """
    if os.path.exists(DATA_PATH):
        print(f"Loading data from {DATA_PATH}...")
        df = pd.read_csv(DATA_PATH)
    else:
        print(f"{DATA_PATH} not found. Generating synthetic employee data...")
        # Generating synthetic data
        np.random.seed(42)
        n_samples = 1000
        
        # Features: Age (22-60), Experience (0-40), Education Level (0=Bachelors, 1=Masters, 2=PhD)
        age = np.random.randint(22, 60, n_samples)
        experience = np.random.randint(0, 40, n_samples)
        # Fix logic: experience shouldn't exceed age - 22
        experience = np.minimum(experience, age - 22)
        education = np.random.randint(0, 3, n_samples)
        
        # Salary = Base + Experience*3000 + Education*10000 + Age*500 + noise
        base_salary = 40000
        noise = np.random.normal(0, 5000, n_samples)
        salary = base_salary + (experience * 3000) + (education * 10000) + (age * 500) + noise
        
        df = pd.DataFrame({
            'Age': age,
            'Experience': experience,
            'Education': education,
            'Salary': salary
        })
        df.to_csv(DATA_PATH, index=False)
        print(f"Synthetic data saved to {DATA_PATH}.")
        
    return df

# ---------------------------------------------------------
# 3. Model Definition
# ---------------------------------------------------------
class SalaryPredictionMLP(nn.Module):
    def __init__(self, input_dim):
        super(SalaryPredictionMLP, self).__init__()
        # Simple Multi-Layer Perceptron
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Output a single continuous value (Salary)
        )
        
    def forward(self, x):
        return self.network(x)

# ---------------------------------------------------------
# 4. Main Execution
# ---------------------------------------------------------
def main():
    # Load Data
    df = load_or_generate_data()
    
    # Separate features and target
    X = df.drop('Salary', axis=1).values
    y = df['Salary'].values.reshape(-1, 1)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocessing: Standardize the features and the target
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32)
    
    # Create DataLoaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Initialize Model, Loss Function, and Optimizer
    input_dim = X_train.shape[1]
    model = SalaryPredictionMLP(input_dim)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training Loop
    print("\nStarting Training...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_X.size(0)
            
        epoch_loss /= len(train_loader.dataset)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}], Loss (MSE): {epoch_loss:.4f}")
            
    # Evaluation
    model.eval()
    with torch.no_grad():
        test_predictions = model(X_test_tensor)
        test_loss = criterion(test_predictions, y_test_tensor)
        
        # Convert scaled predictions back to original values to interpret metrics
        test_preds_orig = scaler_y.inverse_transform(test_predictions.numpy())
        y_test_orig = y_test
        
        mae = np.mean(np.abs(test_preds_orig - y_test_orig))
        print(f"\nTraining Complete.")
        print(f"Test Loss (Scaled MSE): {test_loss.item():.4f}")
        print(f"Mean Absolute Error (Original Scale): ${mae:.2f}")

    # Save the model
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_dim': input_dim,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y
    }, MODEL_SAVE_PATH)
    print(f"Model weights saved to {MODEL_SAVE_PATH}.")

if __name__ == "__main__":
    main()
