import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, time as dt_time
from time import sleep
import io
import os

# Load models and scaler
@st.cache_resource
def load_models():
    # Train models if pkl files don't exist
    if not all([
        os.path.exists('fraud_model_rf.pkl'),
        os.path.exists('fraud_model_lr.pkl'),
        os.path.exists('scaler.pkl'),
        os.path.exists('model_metrics.pkl')
    ]):
        from model_training import train_model
        train_model()
    
    with open('fraud_model_rf.pkl', 'rb') as f:
        model_rf = pickle.load(f)
    with open('fraud_model_lr.pkl', 'rb') as f:
        model_lr = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('model_metrics.pkl', 'rb') as f:
        metrics = pickle.load(f)
    return model_rf, model_lr, scaler, metrics

# Page config
st.set_page_config(page_title="UPI Fraud Detection", page_icon="🔒", layout="wide")

# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []
if 'simulator_running' not in st.session_state:
    st.session_state.simulator_running = False
if 'simulator_count' not in st.session_state:
    st.session_state.simulator_count = 0

# Load models
model_rf, model_lr, scaler, metrics = load_models()

if model_rf is None:
    st.rerun()

# Sidebar - Model Selection
st.sidebar.header("⚙️ Settings")
selected_model = st.sidebar.selectbox(
    "Select ML Model",
    ["Random Forest", "Logistic Regression"],
    help="Choose which model to use for predictions"
)

model = model_rf if selected_model == "Random Forest" else model_lr

# Navigation
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Single Transaction", 
    "📁 Batch Upload", 
    "⚡ Live Simulator",
    "📊 Dashboard",
    "🤖 Model Comparison"
])

# TAB 1: Single Transaction Analysis
with tab1:
    st.title("🔒 UPI Fraud Detection System")
    st.markdown("### Detect fraudulent transactions in real-time")

    # Input form
    st.sidebar.header("Transaction Details")

    # UPI Details
    st.sidebar.subheader("🆔 UPI Information")
    upi_id = st.sidebar.text_input(
        "UPI ID",
        value="user@paytm",
        placeholder="example@upi",
        help="Enter the UPI ID"
    )
    
    phone_number = st.sidebar.text_input(
        "Phone Number",
        value="9876543210",
        placeholder="10-digit number",
        max_chars=10,
        help="Enter 10-digit phone number"
    )
    
    st.sidebar.subheader("💰 Transaction Information")
    
    amount = st.sidebar.number_input(
        "Transaction Amount (₹)",
        min_value=0.0,
        max_value=100000.0,
        value=500.0,
        step=50.0
    )

    transaction_time = st.sidebar.time_input(
        "Transaction Time (HH:MM)",
        value=dt_time(12, 0),
        help="Select the time when transaction occurred"
    )
    time_seconds = transaction_time.hour * 3600 + transaction_time.minute * 60 + transaction_time.second

    distance = st.sidebar.number_input(
        "Distance from Home (km)",
        min_value=0.0,
        max_value=500.0,
        value=10.0,
        step=5.0
    )

    frequency = st.sidebar.number_input(
        "Transaction Frequency (last 24h)",
        min_value=0,
        max_value=50,
        value=3,
        step=1
    )

    # Predict button
    if st.sidebar.button("🔍 Analyze Transaction", type="primary"):
        # Prepare input
        input_data = np.array([[amount, time_seconds, distance, frequency]])
        input_scaled = scaler.transform(input_data)
        
        # Prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        risk_score = probability[1] * 100
        
        # Save to history
        st.session_state.history.append({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'upi_id': upi_id,
            'phone': phone_number,
            'amount': amount,
            'time': transaction_time.strftime('%H:%M'),
            'distance': distance,
            'frequency': frequency,
            'prediction': 'Fraud' if prediction == 1 else 'Safe',
            'risk_score': risk_score,
            'model': selected_model
        })
        
        # Display results
        st.markdown("---")
        st.subheader("Analysis Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.error("🚨 **FRAUDULENT TRANSACTION**")
            else:
                st.success("✅ **SAFE TRANSACTION**")
        
        with col2:
            st.metric("Risk Score", f"{risk_score:.1f}%")
        
        # Risk level
        if risk_score < 30:
            st.info("🟢 Low Risk - Transaction appears normal")
        elif risk_score < 70:
            st.warning("🟡 Medium Risk - Review recommended")
        else:
            st.error("🔴 High Risk - Block transaction")
        
        # Explainable AI - Feature Importance
        st.markdown("---")
        st.subheader("🧠 Why was this flagged?")
        
        feature_names = ['Amount', 'Time', 'Distance', 'Frequency']
        feature_values = [amount, time_seconds, distance, frequency]
        
        if selected_model == "Random Forest":
            importances = model.feature_importances_
        else:
            importances = np.abs(model.coef_[0])
            importances = importances / importances.sum()
        
        # Create explanation dataframe
        explanation_df = pd.DataFrame({
            'Feature': feature_names,
            'Value': feature_values,
            'Importance': importances * 100
        }).sort_values('Importance', ascending=False)
        
        # Bar chart for feature importance
        fig_importance = px.bar(
            explanation_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title='Feature Contribution to Prediction',
            labels={'Importance': 'Importance (%)', 'Feature': 'Transaction Feature'},
            color='Importance',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig_importance, use_container_width=True)
        
        # Detailed explanation
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Feature Analysis:**")
            for _, row in explanation_df.iterrows():
                st.write(f"• **{row['Feature']}**: {row['Importance']:.1f}% influence")
        
        with col2:
            st.markdown("**Risk Factors:**")
            risk_factors = []
            if amount > 1000:
                risk_factors.append("⚠️ High transaction amount")
            if time_seconds < 21600 or time_seconds > 79200:
                risk_factors.append("⚠️ Unusual transaction time")
            if distance > 50:
                risk_factors.append("⚠️ Far from usual location")
            if frequency > 8:
                risk_factors.append("⚠️ High transaction frequency")
            
            if risk_factors:
                for factor in risk_factors:
                    st.write(factor)
            else:
                st.write("✅ No major risk factors detected")
        
        # Transaction details
        with st.expander("📊 Transaction Details"):
            st.write(f"**UPI ID:** {upi_id}")
            st.write(f"**Phone Number:** {phone_number}")
            st.write(f"**Amount:** ₹{amount:,.2f}")
            st.write(f"**Time:** {transaction_time.strftime('%H:%M')}")
            st.write(f"**Time in seconds:** {time_seconds} seconds from midnight")
            st.write(f"**Distance from Home:** {distance:.1f} km")
            st.write(f"**Recent Transactions:** {frequency}")
            st.write(f"**Model Used:** {selected_model}")
            st.write(f"**Fraud Probability:** {risk_score:.2f}%")
            st.write(f"**Safe Probability:** {probability[0]*100:.2f}%")

    # Info section
    st.markdown("---")
    st.markdown("""
    **How it works:**
    - The model analyzes transaction patterns using machine learning
    - Features: Amount, Time, Location, Frequency
    - Choose between Random Forest or Logistic Regression
    - Real-time risk scoring for fraud prevention
    """)

# TAB 2: Batch Upload
with tab2:
    st.title("📁 Batch Transaction Analysis")
    st.markdown("Upload a CSV file with multiple transactions for bulk analysis")
    
    # Sample CSV template
    st.markdown("### 📄 CSV Format Required")
    sample_df = pd.DataFrame({
        'upi_id': ['user1@paytm', 'user2@phonepe', 'user3@gpay'],
        'phone': ['9876543210', '9123456789', '9988776655'],
        'amount': [500, 2000, 150],
        'time': [43200, 3600, 50400],
        'distance_from_home': [10, 120, 5],
        'transaction_frequency': [3, 15, 2]
    })
    st.dataframe(sample_df, use_container_width=True)
    
    # Download template
    csv_template = sample_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download CSV Template",
        data=csv_template,
        file_name="transaction_template.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(batch_df)} transactions")
            
            st.dataframe(batch_df.head(10), use_container_width=True)
            
            if st.button("🔍 Analyze All Transactions", type="primary"):
                with st.spinner("Analyzing transactions..."):
                    # Prepare data
                    X_batch = batch_df[['amount', 'time', 'distance_from_home', 'transaction_frequency']].values
                    X_batch_scaled = scaler.transform(X_batch)
                    
                    # Predictions
                    predictions = model.predict(X_batch_scaled)
                    probabilities = model.predict_proba(X_batch_scaled)[:, 1]
                    
                    # Add results to dataframe
                    batch_df['prediction'] = ['Fraud' if p == 1 else 'Safe' for p in predictions]
                    batch_df['risk_score'] = probabilities * 100
                    
                    # Reorder columns to show UPI info first
                    cols = ['upi_id', 'phone', 'amount', 'time', 'distance_from_home', 'transaction_frequency', 'prediction', 'risk_score']
                    batch_df = batch_df[cols]
                    
                    # Display results
                    st.markdown("---")
                    st.subheader("📊 Batch Analysis Results")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Analyzed", len(batch_df))
                    with col2:
                        fraud_count = (predictions == 1).sum()
                        st.metric("Fraudulent", fraud_count, delta=f"{fraud_count/len(batch_df)*100:.1f}%")
                    with col3:
                        safe_count = (predictions == 0).sum()
                        st.metric("Safe", safe_count)
                    with col4:
                        avg_risk = probabilities.mean() * 100
                        st.metric("Avg Risk", f"{avg_risk:.1f}%")
                    
                    # Visualization
                    fig = px.histogram(
                        batch_df,
                        x='risk_score',
                        color='prediction',
                        title='Risk Score Distribution',
                        nbins=30,
                        color_discrete_map={'Fraud': '#ff4b4b', 'Safe': '#00cc00'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Results table
                    st.dataframe(batch_df, use_container_width=True)
                    
                    # Download results
                    result_csv = batch_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Results",
                        data=result_csv,
                        file_name=f"fraud_analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        type="primary"
                    )
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

# TAB 3: Live Simulator
with tab3:
    st.title("⚡ Real-Time Transaction Simulator")
    st.markdown("Watch live fraud detection in action with simulated transactions")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### 🎮 Controls")
        if st.button("▶️ Start Simulator" if not st.session_state.simulator_running else "⏸️ Stop Simulator", 
                     type="primary"):
            st.session_state.simulator_running = not st.session_state.simulator_running
        
        if st.button("🔄 Reset Counter"):
            st.session_state.simulator_count = 0
            st.rerun()
    
    with col1:
        st.markdown("### 📊 Live Stats")
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        with metric_col1:
            st.metric("Transactions Processed", st.session_state.simulator_count)
        with metric_col2:
            if st.session_state.history:
                recent_fraud = sum(1 for h in st.session_state.history[-20:] if h['prediction'] == 'Fraud')
                st.metric("Recent Fraud (Last 20)", recent_fraud)
            else:
                st.metric("Recent Fraud (Last 20)", 0)
        with metric_col3:
            st.metric("Status", "🟢 Running" if st.session_state.simulator_running else "🔴 Stopped")
    
    st.markdown("---")
    
    # Simulator placeholder
    transaction_placeholder = st.empty()
    
    if st.session_state.simulator_running:
        # Generate random transaction
        from data_preprocessing import generate_random_transaction
        
        trans = generate_random_transaction()
        trans_array = np.array([[trans['amount'], trans['time'], 
                                trans['distance_from_home'], trans['transaction_frequency']]])
        trans_scaled = scaler.transform(trans_array)
        
        prediction = model.predict(trans_scaled)[0]
        probability = model.predict_proba(trans_scaled)[0]
        risk_score = probability[1] * 100
        
        # Save to history
        st.session_state.history.append({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'upi_id': f"user{st.session_state.simulator_count}@upi",
            'phone': f"98765{st.session_state.simulator_count:05d}"[-10:],
            'amount': trans['amount'],
            'time': f"{int(trans['time']//3600):02d}:{int((trans['time']%3600)//60):02d}",
            'distance': trans['distance_from_home'],
            'frequency': trans['transaction_frequency'],
            'prediction': 'Fraud' if prediction == 1 else 'Safe',
            'risk_score': risk_score,
            'model': selected_model
        })
        
        st.session_state.simulator_count += 1
        
        # Display transaction
        with transaction_placeholder.container():
            if prediction == 1:
                st.error("🚨 FRAUD DETECTED!")
            else:
                st.success("✅ SAFE TRANSACTION")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Amount", f"₹{trans['amount']:.2f}")
            with col2:
                st.metric("Time", f"{int(trans['time']//3600):02d}:{int((trans['time']%3600)//60):02d}")
            with col3:
                st.metric("Distance", f"{trans['distance_from_home']:.1f} km")
            with col4:
                st.metric("Risk Score", f"{risk_score:.1f}%")
        
        sleep(2)
        st.rerun()

# TAB 4: Dashboard
with tab4:
    st.title("📊 Analytics Dashboard")
    
    if len(st.session_state.history) == 0:
        st.info("No transactions analyzed yet. Go to other tabs to start analyzing.")
    else:
        df_history = pd.DataFrame(st.session_state.history)
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Transactions", len(df_history))
        with col2:
            fraud_count = len(df_history[df_history['prediction'] == 'Fraud'])
            st.metric("Fraudulent", fraud_count)
        with col3:
            safe_count = len(df_history[df_history['prediction'] == 'Safe'])
            st.metric("Safe", safe_count)
        with col4:
            avg_risk = df_history['risk_score'].mean()
            st.metric("Avg Risk Score", f"{avg_risk:.1f}%")
        
        st.markdown("---")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart - Fraud vs Safe
            fig_pie = px.pie(
                df_history, 
                names='prediction', 
                title='Transaction Distribution',
                color='prediction',
                color_discrete_map={'Fraud': '#ff4b4b', 'Safe': '#00cc00'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Bar chart - Risk score distribution
            fig_bar = px.histogram(
                df_history, 
                x='risk_score', 
                nbins=20,
                title='Risk Score Distribution',
                labels={'risk_score': 'Risk Score (%)', 'count': 'Frequency'}
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Amount vs Risk Score scatter
        fig_scatter = px.scatter(
            df_history, 
            x='amount', 
            y='risk_score',
            color='prediction',
            title='Transaction Amount vs Risk Score',
            labels={'amount': 'Amount (₹)', 'risk_score': 'Risk Score (%)'},
            color_discrete_map={'Fraud': '#ff4b4b', 'Safe': '#00cc00'}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Transaction history table
        st.markdown("### 📋 Transaction History")
        
        # Export button
        csv = df_history.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Report (CSV)",
            data=csv,
            file_name=f"fraud_detection_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="primary"
        )
        
        st.dataframe(
            df_history.sort_values('timestamp', ascending=False),
            use_container_width=True,
            hide_index=True
        )
        
        # Clear history button
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.simulator_count = 0
            st.rerun()

# TAB 5: Model Comparison
with tab5:
    st.title("🤖 Model Comparison")
    st.markdown("Compare performance metrics between Random Forest and Logistic Regression")
    
    # Display metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌲 Random Forest")
        rf_metrics = metrics['Random Forest']
        st.metric("Accuracy", f"{rf_metrics['accuracy']:.4f}")
        st.metric("Precision", f"{rf_metrics['precision']:.4f}")
        st.metric("Recall", f"{rf_metrics['recall']:.4f}")
        st.metric("F1-Score", f"{rf_metrics['f1']:.4f}")
        st.metric("ROC-AUC", f"{rf_metrics['roc_auc']:.4f}")
    
    with col2:
        st.subheader("📈 Logistic Regression")
        lr_metrics = metrics['Logistic Regression']
        st.metric("Accuracy", f"{lr_metrics['accuracy']:.4f}")
        st.metric("Precision", f"{lr_metrics['precision']:.4f}")
        st.metric("Recall", f"{lr_metrics['recall']:.4f}")
        st.metric("F1-Score", f"{lr_metrics['f1']:.4f}")
        st.metric("ROC-AUC", f"{lr_metrics['roc_auc']:.4f}")
    
    st.markdown("---")
    
    # Comparison chart
    comparison_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
        'Random Forest': [rf_metrics['accuracy'], rf_metrics['precision'], 
                         rf_metrics['recall'], rf_metrics['f1'], rf_metrics['roc_auc']],
        'Logistic Regression': [lr_metrics['accuracy'], lr_metrics['precision'], 
                               lr_metrics['recall'], lr_metrics['f1'], lr_metrics['roc_auc']]
    })
    
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Random Forest', x=comparison_df['Metric'], 
                         y=comparison_df['Random Forest'], marker_color='#00cc00'))
    fig.add_trace(go.Bar(name='Logistic Regression', x=comparison_df['Metric'], 
                         y=comparison_df['Logistic Regression'], marker_color='#ff4b4b'))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Metrics',
        yaxis_title='Score',
        barmode='group',
        yaxis_range=[0, 1]
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Recommendations
    st.markdown("---")
    st.subheader("💡 Recommendations")
    
    if rf_metrics['accuracy'] > lr_metrics['accuracy']:
        st.success("✅ **Random Forest** performs better overall with higher accuracy")
    else:
        st.success("✅ **Logistic Regression** performs better overall with higher accuracy")
    
    st.info("""
    **When to use each model:**
    - **Random Forest**: Better for complex patterns, handles non-linear relationships well
    - **Logistic Regression**: Faster predictions, more interpretable, works well for linear patterns
    """)
