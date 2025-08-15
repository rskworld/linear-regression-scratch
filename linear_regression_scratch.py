"""
Linear Regression from Scratch
-----------------------------
Implementation of linear regression using gradient descent optimization.

Author: Molla Samser
Email: help@rskworld.in
Website: https://rskworld.in
Phone: +91 9330539277

Professional Services Available:
- Custom ML model development
- Data analysis and visualization
- Production deployment solutions
- Code optimization and consulting
- Training and workshops

Contact for paid services: help@rskworld.in
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os

class LinearRegressionScratch:
    """
    Linear Regression implementation from scratch using gradient descent.
    
    For professional support or custom implementations, contact:
    - Email: help@rskworld.in
    - Website: https://rskworld.in
    - Phone: +91 9330539277
    """
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        """Initialize the model parameters.
        
        For professional support or custom implementations, contact help@rskworld.in
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def fit(self, X, y):
        """Train the model on the input data."""
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient Descent
        for _ in range(self.n_iterations):
            # Predictions
            y_pred = np.dot(X, self.weights) + self.bias
            
            # Compute gradients
            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Calculate and store cost for visualization
            cost = (1/(2*n_samples)) * np.sum((y_pred - y)**2)
            self.cost_history.append(cost)
    
    def predict(self, X):
        """Make predictions using the trained model."""
        return np.dot(X, self.weights) + self.bias

def display_contact_info():
    """Display contact information for professional services."""
    print("\n" + "="*60)
    print("PROFESSIONAL SERVICES AVAILABLE".center(60))
    print("="*60)
    print("\nFor custom implementations, consulting, or support:")
    print("\nContact:")
    print("  Molla Samser")
    print("  Email: help@rskworld.in")
    print("  Website: https://rskworld.in")
    print("  Phone/WhatsApp: +91 9330539277")
    print("  Business Hours: 10:00 AM - 7:00 PM IST (Monday-Saturday)")
    print("\nServices:")
    print("  - Custom ML model development")
    print("  - Data analysis and visualization")
    print("  - Production deployment solutions")
    print("  - Code optimization and consulting")
    print("  - Training and workshops")
    print("\n" + "="*60 + "\n")

def plot_cost_history(model, title="Cost Function History"):
    """Plot the cost function history."""
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(model.cost_history)), model.cost_history, 'b-')
    plt.title(title)
    plt.xlabel('Iteration')
    plt.ylabel('Cost')
    plt.grid(True)
    
    # Add contact watermark
    plt.figtext(0.5, 0.01, "Professional Support: help@rskworld.in | +91 9330539277 | rskworld.in", 
                ha="center", fontsize=8, bbox={"facecolor":"orange", "alpha":0.2, "pad":5})
    
    # Create images directory if it doesn't exist
    os.makedirs('images', exist_ok=True)
    plt.savefig('images/cost_history.png')
    plt.close()

def plot_predictions(X, y, y_pred, title="Linear Regression Predictions"):
    """Plot actual vs predicted values."""
    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, color='blue', label='Actual')
    plt.plot(X, y_pred, color='red', linewidth=2, label='Predicted')
    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    
    # Add contact watermark
    plt.figtext(0.5, 0.01, "Professional Support: help@rskworld.in | +91 9330539277 | rskworld.in", 
                ha="center", fontsize=8, bbox={"facecolor":"orange", "alpha":0.2, "pad":5})
    
    # Create images directory if it doesn't exist
    os.makedirs('images', exist_ok=True)
    plt.savefig('images/predictions.png')
    plt.close()

def main():
    # Display contact information
    display_contact_info()
    
    # Create sample data
    np.random.seed(42)
    X = 2 * np.random.rand(100, 1)
    y = 4 + 3 * X + np.random.randn(100, 1)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train our model
    print("\n" + "="*60)
    print("TRAINING OUR LINEAR REGRESSION MODEL".center(60))
    print("="*60)
    model = LinearRegressionScratch(learning_rate=0.1, n_iterations=1000)
    model.fit(X_train, y_train.ravel())
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = np.mean((y_pred - y_test.ravel())**2)
    r2 = 1 - (np.sum((y_test.ravel() - y_pred)**2) / 
              np.sum((y_test.ravel() - np.mean(y_test.ravel()))**2))
    
    print("\nOur Model Performance:")
    print(f"Weights: {model.weights[0]:.4f}, Bias: {model.bias:.4f}")
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    # Compare with scikit-learn
    print("\n" + "="*60)
    print("COMPARISON WITH SCIKIT-LEARN".center(60))
    print("="*60)
    print("\nTraining scikit-learn's Linear Regression model...")
    sk_model = LinearRegression()
    sk_model.fit(X_train, y_train)
    y_pred_sk = sk_model.predict(X_test)
    
    print("\nscikit-learn Model Performance:")
    print(f"Weights: {sk_model.coef_[0][0]:.4f}, Bias: {sk_model.intercept_[0]:.4f}")
    print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred_sk):.4f}")
    print(f"R² Score: {r2_score(y_test, y_pred_sk):.4f}")
    
    # Create images directory if it doesn't exist
    os.makedirs('images', exist_ok=True)
    
    # Plot results
    plot_cost_history(model, "Cost Function History (Our Implementation)")
    plot_predictions(X_test, y_test, y_pred, "Our Model Predictions")
    
    print("\n" + "="*60)
    print("VISUALIZATIONS SAVED".center(60))
    print("="*60)
    print("\nVisualizations have been saved to the 'images' directory.")
    
    # Display contact information again at the end
    display_contact_info()

if __name__ == "__main__":
    main()
