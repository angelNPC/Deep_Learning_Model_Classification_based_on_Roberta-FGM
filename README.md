# Deep_Learning_Model_Classification_based_on_Roberta-FGM

This repository implements a **Chinese dialogue classification model** using **RoBERTa** with adversarial training support.  
The pipeline includes **data cleaning**, **model training**, and **model evaluation**.

---

## 📄 01_data_clean_summary_statistics.ipynb
**Description:**  
Jupyter Notebook for **data preprocessing and exploratory analysis**.  
- Cleans and standardizes raw dialogue data (handles missing values, removes special characters).  
- Converts Traditional Chinese text into Simplified Chinese.  
- Performs descriptive statistics (e.g., text length distributions).  
- Prepares structured datasets for training and testing.

---

## 📄 02_data_train_final_pk.py
**Description:**  
Python script for **training the classification model**.  
- Defines `MyDataset` for tokenization and batching of text data.  
- Implements `MyModel`, a classifier built on top of **Chinese RoBERTa**.  
- Supports adversarial training via **Fast Gradient Method (FGM)**.  
- Contains `train()` function with training loop, validation, early stopping, and checkpoint saving.  
- Workflow:  
  1. Loads labeled Excel dataset.  
  2. Preprocesses data.  
  3. Splits into training/validation/test sets.
  4. Trains the model with weighted cross-entropy loss.  
  5. Saves the best-performing model.  

---

## 📄 03_test_model.py
**Description:**  
Python script for **evaluating the trained model** on test data.  
- Loads the saved model checkpoint.  
- Preprocesses held-out test samples.  
- Evaluates performance (accuracy, precision, recall, F1-score).  
- Outputs a `classification_report` for detailed analysis.  

  
