"""
Convert Python script to Jupyter Notebook with enhanced features
-------------------------------------------------------------
This script converts the linear_regression_scratch.py file into a feature-rich Jupyter Notebook.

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
"""

import json
import os
import sys
import logging
import nbformat as nbf
from pathlib import Path
from datetime import datetime
from textwrap import dedent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('notebook_conversion.log'),
        logging.StreamHandler()
    ]
)

class NotebookEnhancer:
    """Class to enhance Jupyter Notebook with additional features and formatting."""
    
    def __init__(self, input_file='linear_regression_scratch.py', output_file=None):
        self.input_file = Path(input_file)
        self.output_file = output_file or self.input_file.with_suffix('.ipynb')
        self.nb = nbf.v4.new_notebook()
        self.cells = []
        
    def add_contact_cell(self):
        """Add a contact information cell to the notebook."""
        contact_cell = nbf.v4.new_markdown_cell("""
        # Linear Regression from Scratch
        ## Professional Machine Learning Implementation
        
        ---
        ### Contact Information
        **Molla Samser**  
        Email: help@rskworld.in  
        Website: [rskworld.in](https://rskworld.in)  
        Phone/WhatsApp: +91 9330539277
        
        ### Professional Services
        - Custom ML model development
        - Data analysis and visualization
        - Production deployment solutions
        - Code optimization and consulting
        - Training and workshops
        
        *Contact us for professional services and custom implementations.*
        """)
        self.cells.append(contact_cell)
    
    def add_table_of_contents(self):
        """Add an interactive table of contents."""
        toc_cell = nbf.v4.new_markdown_cell("""
        ## Table of Contents
        1. [Setup and Imports](#setup-and-imports)
        2. [Linear Regression Implementation](#linear-regression-implementation)
        3. [Training and Evaluation](#training-and-evaluation)
        4. [Visualization](#visualization)
        5. [Comparison with scikit-learn](#comparison-with-scikitlearn)
        6. [Advanced Features](#advanced-features)
        7. [Conclusion](#conclusion)
        """)
        self.cells.append(toc_cell)
    
    def add_imports_cell(self):
        """Add a cell with all necessary imports."""
        imports = """
        # Standard library imports
        import os
        import sys
        from pathlib import Path
        
        # Third-party imports
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import mean_squared_error, r2_score
        
        # Configure plotting style
        plt.style.use('seaborn')
        sns.set_palette("husl")
        %matplotlib inline
        
        # Set random seed for reproducibility
        np.random.seed(42)
        
        print("\u2705 All required packages are imported successfully!")
        """
        self.cells.append(nbf.v4.new_code_cell(imports))
    
    def add_interactive_visualization(self):
        """Add interactive visualization using Plotly."""
        viz_cell = nbf.v4.new_code_cell("""
        # Interactive visualization with Plotly (uncomment to use)
        try:
            import plotly.express as px
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            
            print("\u2705 Interactive visualization with Plotly is available!")
            
            # Example of interactive plot
            def plot_interactive_cost_history(model, title="Cost Function History"):
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=model.cost_history,
                    mode='lines+markers',
                    name='Cost',
                    line=dict(color='royalblue', width=2)
                ))
                fig.update_layout(
                    title=title,
                    xaxis_title='Iteration',
                    yaxis_title='Cost',
                    template='plotly_white'
                )
                fig.show()
                
            print("Function 'plot_interactive_cost_history' is ready to use!")
            
        except ImportError:
            print("\u26A0\uFE0F Plotly is not installed. For interactive visualizations, install it with:\n"
                  "!pip install plotly")
        """)
        self.cells.append(viz_cell)
    
    def add_advanced_features(self):
        """Add advanced features section."""
        # Feature scaling
        scaling_cell = nbf.v4.new_markdown_cell("""
        ## Advanced Features
        
        ### Feature Scaling
        Feature scaling can significantly improve the performance of gradient descent.
        Here's how to implement standardization:
        """)
        
        scaling_code = """
        def standardize_features(X):
            """Standardize features by removing the mean and scaling to unit variance."""
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            return (X - mean) / std, mean, std
            
        # Example usage:
        # X_scaled, X_mean, X_std = standardize_features(X)
        """
        
        self.cells.extend([
            scaling_cell,
            nbf.v4.new_code_cell(scaling_code),
            nbf.v4.new_markdown_cell("### Regularization\nRegularization helps prevent overfitting. Here's how to add L2 regularization:"),
            nbf.v4.new_code_cell("""
            class LinearRegressionWithRegularization:
                def __init__(self, learning_rate=0.01, n_iterations=1000, lambda_param=0.1):
                    self.learning_rate = learning_rate
                    self.n_iterations = n_iterations
                    self.lambda_param = lambda_param
                    self.weights = None
                    self.bias = None
                    self.cost_history = []
                
                def fit(self, X, y):
                    n_samples, n_features = X.shape
                    self.weights = np.zeros(n_features)
                    self.bias = 0
                    
                    for _ in range(self.n_iterations):
                        y_pred = np.dot(X, self.weights) + self.bias
                        
                        # Compute gradients with L2 regularization
                        dw = (1/n_samples) * np.dot(X.T, (y_pred - y)) + (self.lambda_param/n_samples) * self.weights
                        db = (1/n_samples) * np.sum(y_pred - y)
                        
                        self.weights -= self.learning_rate * dw
                        self.bias -= self.learning_rate * db
                        
                        # Compute cost with L2 regularization
                        cost = (1/(2*n_samples)) * np.sum((y_pred - y)**2) + \
                               (self.lambda_param/(2*n_samples)) * np.sum(self.weights**2)
                        self.cost_history.append(cost)
                
                def predict(self, X):
                    return np.dot(X, self.weights) + self.bias
            """)
        ])
    
    def add_conclusion(self):
        """Add a conclusion section with next steps."""
        conclusion = nbf.v4.new_markdown_cell("""
        ## Conclusion and Next Steps
        
        Congratulations! You've successfully implemented linear regression from scratch. Here are some next steps:
        
        1. **Experiment with different learning rates** to see how it affects convergence
        2. **Try different datasets** to test the robustness of your implementation
        3. **Add more features** like momentum or adaptive learning rates
        4. **Compare with other algorithms** like Ridge or Lasso regression
        
        ### Professional Services
        
        Need help with your machine learning project? Our professional services include:
        
        - Custom ML model development
        - Data analysis and visualization
        - Production deployment solutions
        - Code optimization and consulting
        - Training and workshops
        
        **Contact us today!**  
        Email: help@rskworld.in  
        Website: [rskworld.in](https://rskworld.in)  
        Phone/WhatsApp: +91 9330539277
        
        ---
        * 2023 RSK World. All rights reserved.*
        """)
        self.cells.append(conclusion)
    
    def convert(self):
        """Convert the Python script to a Jupyter notebook."""
        try:
            logging.info(f"Starting conversion of {self.input_file}")
            
            # Add all sections to the notebook
            self.add_contact_cell()
            self.add_table_of_contents()
            self.add_imports_cell()
            
            # Add the main content from the Python file
            with open(self.input_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split content into logical sections
            sections = [s.strip() for s in content.split('\n\n\n') if s.strip()]
            
            for section in sections:
                if section.startswith('def ') or section.startswith('class '):
                    self.cells.append(nbf.v4.new_code_cell(section))
                elif '=' in section and 'import' not in section:
                    self.cells.append(nbf.v4.new_code_cell(section))
                else:
                    self.cells.append(nbf.v4.new_markdown_cell(section))
            
            # Add advanced features
            self.add_interactive_visualization()
            self.add_advanced_features()
            self.add_conclusion()
            
            # Add all cells to the notebook
            self.nb['cells'] = self.cells
            
            # Write the notebook to a file
            with open(self.output_file, 'w', encoding='utf-8') as f:
                nbf.write(self.nb, f)
            
            logging.info(f"Successfully created notebook: {self.output_file}")
            return True
            
        except Exception as e:
            logging.error(f"Error during conversion: {str(e)}")
            return False

def main():
    """Main function to handle command line arguments and execute conversion."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert Python script to Jupyter Notebook with enhanced features')
    parser.add_argument('input_file', nargs='?', default='linear_regression_scratch.py',
                       help='Input Python file (default: linear_regression_scratch.py)')
    parser.add_argument('-o', '--output', help='Output notebook file (default: <input_file>.ipynb)')
    
    args = parser.parse_args()
    
    converter = NotebookEnhancer(
        input_file=args.input_file,
        output_file=args.output
    )
    
    if converter.convert():
        print(f"\n\u2705 Successfully created enhanced notebook: {converter.output_file}")
        print("\nFor professional services and support, please contact:")
        print("Email: help@rskworld.in")
        print("Phone/WhatsApp: +91 9330539277")
        print("Website: https://rskworld.in")
        return 0
    else:
        print("\n\u26A0\uFE0F Failed to create notebook. Check the log file for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
