
# Sentiment Classification of E-Commerce Product Reviews

This project focuses on sentiment classification of product reviews from an e-commerce platform, aiming to predict whether a review is positive, negative, or neutral. The notebook compares traditional machine learning methods like **TF-IDF + Logistic Regression** with deep learning approaches using **LSTM** (Long Short-Term Memory). Additionally, **Explainable AI** methods such as **SHAP** are employed to interpret the model's predictions and identify the key factors influencing sentiment classification.

## **Research Questions**
1. How accurately can machine learning models classify the sentiment of e-commerce product reviews (positive, neutral, negative)?
2. Which model — traditional machine learning (e.g., TF-IDF + ML) or deep learning (e.g., LSTM) — performs better for sentiment analysis?
3. What are the most significant features driving the sentiment predictions, and how can SHAP analysis help interpret the model's decisions?

## **Dataset Details**
- **Name:** Amazon Product Reviews Dataset (e.g., Electronics, Books, etc.)
- **Source:** UCSD / Kaggle
- **Contributors:** The dataset includes customer reviews with ratings from 1–5, each labeled as positive, neutral, or negative. Reviews are based on text comments provided by customers.

## **Libraries Used**
- **pandas** for data manipulation and analysis.
- **matplotlib** and **seaborn** for data visualization.
- **scikit-learn** for traditional machine learning models and evaluation.
- **tensorflow** for deep learning models like LSTM.
- **SHAP** for model interpretability and feature importance analysis.

## **Steps Performed in the Notebook**
1. **Import Libraries:** Import necessary libraries for data manipulation, machine learning, and deep learning model building.
2. **Load Dataset:** Load the Amazon reviews dataset and perform an initial inspection.
3. **Text Preprocessing:**
   - Clean and preprocess review text by removing stopwords and punctuation.
   - Tokenize and clean the text for both traditional and deep learning models.
4. **Feature Engineering:**
   - Generate **TF-IDF (Term Frequency-Inverse Document Frequency)** features for machine learning models.
   - Build and train an **LSTM** model for sentiment classification.
5. **Model Training and Evaluation:**
   - Train a **Logistic Regression** model with **TF-IDF** features.
   - Train an **LSTM** model for sentiment analysis on the processed text.
   - Evaluate models using accuracy, precision, recall, and F1-score.
6. **Hyperparameter Tuning:** Fine-tune the models to improve performance.
7. **Explainable AI (SHAP Analysis):** Use **SHAP values** to interpret the sentiment classification model and identify the most important words/features.
8. **Model Comparison:** Compare the traditional machine learning approach (TF-IDF + Logistic Regression) with the deep learning approach (LSTM) based on performance metrics and explainability.

## **How to Run the Notebook**
1. Clone the repository to your local machine.
2. Install the required libraries:
   ```bash
   pip install pandas matplotlib seaborn scikit-learn tensorflow shap
   ```
3. Download the **Amazon Product Reviews Dataset** or use your own dataset of e-commerce product reviews.
4. Open the notebook in **Jupyter Notebook** or **Google Colab**.
5. Execute all the cells to perform data preprocessing, model training, and evaluation.

## **Results**
The notebook compares the performance of traditional machine learning models and deep learning models for sentiment classification. The **LSTM model** achieves better performance on the sentiment classification task compared to the TF-IDF + Logistic Regression approach. **SHAP analysis** provides insights into the words/features that have the most significant impact on sentiment predictions.

## **Contributions**
Feel free to contribute by:
- Adding new machine learning algorithms for sentiment classification.
- Enhancing the text preprocessing and feature engineering steps.
- Improving the model interpretability using other explainability techniques.

## **License**
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.
