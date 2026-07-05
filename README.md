# Employee Salary Prediction Model

This project features a simple Multilayer Perceptron (MLP) built with PyTorch to predict employee salaries based on demographic and professional features (Age, Experience, and Education). 

## Project Structure

- `train.py`: Script to generate a synthetic dataset (if a dataset isn't provided), preprocess the data using standard scaling, train the MLP model, and save the model weights alongside the data scalers.
- `predict.py`: An interactive command-line script to load the trained model and scalers, take user input for an employee's details, and output a predicted salary.
- `requirements.txt`: Project dependencies.

## Neural Network Architecture

The prediction model uses a feed-forward deep neural network (Multilayer Perceptron). The specific architecture is as follows:

- **Input Layer**: 3 features (`Age`, `Experience`, `Education`). The data is standardized using scikit-learn's `StandardScaler` to have a mean of 0 and a standard deviation of 1 before feeding it to the network.
- **Hidden Layer 1**: Fully connected (Linear) layer with 64 neurons, followed by a **ReLU** (Rectified Linear Unit) activation function to introduce non-linearity.
- **Hidden Layer 2**: Fully connected (Linear) layer with 32 neurons, followed by a **ReLU** activation function.
- **Output Layer**: A single neuron (Linear layer without activation) to output the predicted continuous salary value.

**Training Details**:
- **Loss Function**: Mean Squared Error (MSELoss).
- **Optimizer**: Adam optimizer with a learning rate of `0.001`.
- **Batch Size**: 32.
- **Epochs**: 100.

## Installation

To run the code locally, you will need Python 3 installed. It is highly recommended to use a virtual environment.

1. Navigate to the project directory in your terminal:
   ```powershell
   cd path\to\project
   ```

2. Install the required dependencies using pip:
   ```powershell
   pip install -r requirements.txt
   ```

## Usage

### 1. Training the Model
Before you can make predictions, you need to train the model. 

Run the training script:
```powershell
python train.py
```

**What happens when you run this?**
- If `salary_data.csv` does not exist in your directory, the script automatically generates a 1,000-row synthetic dataset based on logical salary rules with some gaussian noise.
- It splits the data (80% training, 20% testing).
- It normalizes both the features and the target variables.
- It trains the neural network and reports the Mean Squared Error (MSE) per epoch and the final Mean Absolute Error (MAE) on the test set.
- It saves the model's weights and the data scalers (`scaler_X`, `scaler_y`) into a file named `salary_mlp_model.pth`.

### 2. Making Predictions
Once the model is trained and `salary_mlp_model.pth` is generated, you can use the interactive prediction tool.

Run the prediction script:
```powershell
python predict.py
```

The terminal will prompt you to enter the following details:
- **Age**: (e.g., 30)
- **Experience**: Years of professional experience (e.g., 5)
- **Education Level**: `0` for Bachelor's, `1` for Master's, `2` for PhD

After submitting these details, the model will output the predicted salary based on the learned patterns! To exit the prompt, press `Ctrl+C`.
