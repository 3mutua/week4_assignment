"""Predictive Analytics for Resource Allocation
Dataset: Breast Cancer Wisconsin Dataset
Goal: Predict issue priority (malignant=High, benign=Low)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import os
from datetime import datetime

class PredictiveModel:
    def __init__(self):
        """Initialize the predictive model"""
        self.model = None
        self.scaler = StandardScaler()
        self.results_dir = "results"
        self.create_results_directory()
        
    def create_results_directory(self):
        """Create directory for saving results"""
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
            print(f"✅ Created results directory: {self.results_dir}")
    
    def load_and_explore_data(self):
        """Load the breast cancer dataset and explore its structure"""
        print("📊 Loading Breast Cancer Dataset...")
        
        # Load dataset
        data = load_breast_cancer()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        
        # Map targets to priority levels for our scenario
        # 0 = malignant = High Priority
        # 1 = benign = Low Priority
        df['priority'] = df['target'].map({0: 'High', 1: 'Low'})
        
        print(f"Dataset shape: {df.shape}")
        print(f"Features: {len(data.feature_names)}")
        print(f"Target distribution:\n{df['priority'].value_counts()}")
        
        # Save dataset info
        with open(f"{self.results_dir}/dataset_info.txt", "w") as f:
            f.write("Breast Cancer Dataset Analysis\n")
            f.write("=" * 40 + "\n")
            f.write(f"Dataset shape: {df.shape}\n")
            f.write(f"Features: {len(data.feature_names)}\n")
            f.write(f"Target distribution:\n{df['priority'].value_counts()}\n\n")
            f.write("Feature names:\n")
            for feature in data.feature_names:
                f.write(f"- {feature}\n")
        
        return df, data
    
    def preprocess_data(self, df):
        """Preprocess the data: clean, scale, and split"""
        print("🔄 Preprocessing data...")
        
        # Separate features and target
        X = df.drop(['target', 'priority'], axis=1)
        y = df['priority']  # Using priority labels for our scenario
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Training set: {X_train_scaled.shape}")
        print(f"Test set: {X_test_scaled.shape}")
        print(f"Training labels: {y_train.value_counts().to_dict()}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, X.columns
    
    def train_model(self, X_train, y_train):
        """Train the Random Forest model"""
        print("🤖 Training Random Forest Model...")
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10,
            min_samples_split=5
        )
        
        self.model.fit(X_train, y_train)
        print("✅ Model training completed!")
        
        return self.model
    
    def evaluate_model(self, model, X_test, y_test, feature_names):
        """Evaluate model performance and save results"""
        print("📈 Evaluating Model Performance...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, pos_label='High')
        
        print(f"Model Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Save performance metrics
        self.save_performance_metrics(accuracy, f1, y_test, y_pred)
        
        # Generate and save plots
        self.save_plots(model, y_test, y_pred, feature_names, y_pred_proba)
        
        # Save predictions
        self.save_predictions(X_test, y_test, y_pred, y_pred_proba, feature_names)
        
        return accuracy, f1
    
    def save_performance_metrics(self, accuracy, f1, y_test, y_pred):
        """Save performance metrics to file"""
        with open(f"{self.results_dir}/model_performance.txt", "w") as f:
            f.write("Predictive Model Performance Report\n")
            f.write("=" * 50 + "\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("MODEL: Random Forest Classifier\n")
            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"F1-Score: {f1:.4f}\n\n")
            
            f.write("Classification Report:\n")
            f.write(classification_report(y_test, y_pred))
            f.write("\n")
            
            f.write("Confusion Matrix:\n")
            cm = confusion_matrix(y_test, y_pred)
            f.write(str(cm))
            f.write("\n\n")
            
            f.write("Interpretation:\n")
            f.write("- High Priority (Malignant): Critical issues requiring immediate attention\n")
            f.write("- Low Priority (Benign): Normal issues that can be handled routinely\n")
    
    def save_plots(self, model, y_test, y_pred, feature_names, y_pred_proba):
        """Generate and save visualization plots"""
        print("📊 Generating plots...")
        
        # Set style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_xlabel('Predicted')
        axes[0,0].set_ylabel('Actual')
        
        # 2. Feature Importance
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        axes[0,1].barh(feature_importance['feature'][-10:], 
                      feature_importance['importance'][-10:])
        axes[0,1].set_title('Top 10 Feature Importance')
        axes[0,1].set_xlabel('Importance')
        
        # 3. Prediction Probabilities
        high_priority_proba = y_pred_proba[:, 0]  # Probability of High priority
        axes[1,0].hist(high_priority_proba, bins=20, alpha=0.7, color='red')
        axes[1,0].set_title('Distribution of High Priority Probabilities')
        axes[1,0].set_xlabel('Probability of High Priority')
        axes[1,0].set_ylabel('Count')
        
        # 4. Actual vs Predicted
        actual_counts = pd.Series(y_test).value_counts()
        predicted_counts = pd.Series(y_pred).value_counts()
        
        x = np.arange(len(actual_counts))
        width = 0.35
        axes[1,1].bar(x - width/2, actual_counts.values, width, label='Actual', alpha=0.7)
        axes[1,1].bar(x + width/2, predicted_counts.values, width, label='Predicted', alpha=0.7)
        axes[1,1].set_title('Actual vs Predicted Distribution')
        axes[1,1].set_xlabel('Priority Level')
        axes[1,1].set_ylabel('Count')
        axes[1,1].set_xticks(x)
        axes[1,1].set_xticklabels(actual_counts.index)
        axes[1,1].legend()
        
        plt.tight_layout()
        plt.savefig(f"{self.results_dir}/model_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Separate feature importance plot
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feature_importance.tail(10), y='feature', x='importance', palette='viridis')
        plt.title('Top 10 Most Important Features for Issue Priority Prediction')
        plt.xlabel('Feature Importance')
        plt.tight_layout()
        plt.savefig(f"{self.results_dir}/feature_importance.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Plots saved successfully!")
    
    def save_predictions(self, X_test, y_test, y_pred, y_pred_proba, feature_names):
        """Save prediction results to CSV"""
        predictions_df = pd.DataFrame(X_test, columns=feature_names)
        predictions_df['Actual_Priority'] = y_test.values
        predictions_df['Predicted_Priority'] = y_pred
        predictions_df['Probability_High'] = y_pred_proba[:, 0]
        predictions_df['Probability_Low'] = y_pred_proba[:, 1]
        predictions_df['Correct_Prediction'] = (y_test.values == y_pred)
        
        predictions_df.to_csv(f"{self.results_dir}/predictions.csv", index=False)
        print("✅ Predictions saved to CSV!")
    
    def save_model(self):
        """Save the trained model and scaler"""
        if self.model:
            joblib.dump(self.model, f"{self.results_dir}/random_forest_model.pkl")
            joblib.dump(self.scaler, f"{self.results_dir}/scaler.pkl")
            print("✅ Model and scaler saved!")
    
    def run_complete_analysis(self):
        """Run the complete predictive analysis pipeline"""
        print("🚀 Starting Predictive Analytics Pipeline...")
        print("=" * 60)
        
        try:
            # Step 1: Load and explore data
            df, data = self.load_and_explore_data()
            
            # Step 2: Preprocess data
            X_train, X_test, y_train, y_test, feature_names = self.preprocess_data(df)
            
            # Step 3: Train model
            model = self.train_model(X_train, y_train)
            
            # Step 4: Evaluate model
            accuracy, f1 = self.evaluate_model(model, X_test, y_test, feature_names)
            
            # Step 5: Save model
            self.save_model()
            
            # Final summary
            print("\n" + "=" * 60)
            print("🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            print(f"📊 Final Results:")
            print(f"   Accuracy: {accuracy:.4f}")
            print(f"   F1-Score: {f1:.4f}")
            print(f"📁 Results saved in: {self.results_dir}/")
            print(f"   - model_performance.txt")
            print(f"   - model_analysis.png")
            print(f"   - feature_importance.png")
            print(f"   - predictions.csv")
            print(f"   - random_forest_model.pkl")
            
        except Exception as e:
            print(f"❌ Error in analysis: {e}")
            raise

def main():
    """Main function to run the predictive analysis"""
    print("AI-Powered Resource Allocation Predictor")
    print("Predictive Analytics for Software Issue Prioritization")
    print("Based on Breast Cancer Wisconsin Dataset\n")
    
    # Initialize and run the model
    predictor = PredictiveModel()
    predictor.run_complete_analysis()

if __name__ == "__main__":
    main()