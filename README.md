# 🔒 UPI Fraud Detection System

A machine learning-powered fraud detection system built for hackathon prototype.

## Features

- **Real-time fraud detection** using Random Forest classifier
- **Risk scoring** for each transaction
- **Interactive web interface** built with Streamlit
- **Synthetic dataset generation** for demo purposes
- **Model evaluation metrics** (Accuracy, ROC-AUC, Confusion Matrix)

## Project Structure

```
UPI FRAUD DETECTION/
├── data_preprocessing.py   # Data generation and preprocessing
├── model_training.py        # Model training and evaluation
├── app.py                   # Streamlit web interface
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation

1. **Clone or navigate to the project directory**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Step 1: Train the Model

Run the training script to generate synthetic data and train the model:

```bash
python model_training.py
```

This will:
- Generate a synthetic fraud dataset (10,000 transactions)
- Train a Random Forest classifier
- Display model performance metrics
- Save the trained model, scaler, and feature names

### Step 2: Launch the Web App

Start the Streamlit application:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Step 3: Test Transactions

Use the sidebar to input transaction details:
- **Transaction Amount**: Amount in rupees
- **Transaction Time**: Time of day (in seconds from midnight)
- **Distance from Home**: Distance in kilometers
- **Transaction Frequency**: Number of transactions in last 24 hours

Click "Analyze Transaction" to get fraud prediction and risk score.

## Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: 
  - Transaction amount
  - Transaction time
  - Distance from home location
  - Transaction frequency
- **Performance**: ~95%+ accuracy on synthetic data
- **Output**: Binary classification (Fraud/Not Fraud) + Risk Score (0-100%)

## Example Test Cases

**Safe Transaction:**
- Amount: ₹500
- Time: 43200 (12:00 PM)
- Distance: 5 km
- Frequency: 3 transactions

**Suspicious Transaction:**
- Amount: ₹5000
- Time: 3600 (1:00 AM)
- Distance: 150 km
- Frequency: 15 transactions

## Future Enhancements

- Integration with real UPI transaction data
- Additional features (merchant type, device info, IP address)
- Deep learning models (LSTM, Autoencoders)
- Real-time alerts and notifications
- Dashboard with analytics and trends

## Technologies Used

- **Python 3.8+**
- **Pandas** - Data manipulation
- **Scikit-learn** - Machine learning
- **Streamlit** - Web interface
- **NumPy** - Numerical computing

## Deployed
- **Live Link** - https://upifrauddetection.streamlit.app/
## License

MIT License - Free for hackathon and educational use

---
**Built for Hackathon Prototype** 🚀
