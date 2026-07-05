import os
import torch
import numpy as np
from train import SalaryPredictionMLP

MODEL_SAVE_PATH = "salary_mlp_model.pth"

def main():
    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"Error: Model file '{MODEL_SAVE_PATH}' not found.")
        print("Please run 'python train.py' first to train and save the model.")
        return

    # Load the saved model and scalers
    # Note: Using weights_only=False since we're loading custom objects (scalers)
    # in a trusted environment.
    print(f"Loading model from {MODEL_SAVE_PATH}...")
    checkpoint = torch.load(MODEL_SAVE_PATH, weights_only=False)
    
    if 'scaler_X' not in checkpoint or 'scaler_y' not in checkpoint:
        print("Error: The saved model does not contain the data scalers.")
        print("Please run 'python train.py' again to save the model with scalers.")
        return

    input_dim = checkpoint['input_dim']
    scaler_X = checkpoint['scaler_X']
    scaler_y = checkpoint['scaler_y']
    
    # Initialize the model and load weights
    model = SalaryPredictionMLP(input_dim)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("\n--- Employee Salary Predictor ---")
    print("Press Ctrl+C to exit at any time.\n")
    
    while True:
        try:
            print("-" * 30)
            age_str = input("Age (e.g., 30): ").strip()
            if not age_str: continue
            age = float(age_str)
            
            experience_str = input("Experience in years (e.g., 5): ").strip()
            if not experience_str: continue
            experience = float(experience_str)
            
            print("Education Level: 0 = Bachelor's, 1 = Master's, 2 = PhD")
            education_str = input("Education Level (0/1/2): ").strip()
            if not education_str: continue
            education = float(education_str)
            
            # Format input as a numpy array
            # The features order in train.py was: Age, Experience, Education
            features = np.array([[age, experience, education]])
            
            # Scale the features
            features_scaled = scaler_X.transform(features)
            
            # Convert to tensor
            features_tensor = torch.tensor(features_scaled, dtype=torch.float32)
            
            # Predict
            with torch.no_grad():
                prediction_scaled = model(features_tensor)
            
            # Inverse transform the prediction
            prediction = scaler_y.inverse_transform(prediction_scaled.numpy())
            
            predicted_salary = prediction[0][0]
            print(f"\n=> Predicted Salary: ${predicted_salary:,.2f}\n")
            
        except ValueError:
            print("Invalid input. Please enter valid numbers.")
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
