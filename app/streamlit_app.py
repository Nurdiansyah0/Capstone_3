"""Streamlit web application for Saudi Used Cars Price Prediction."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.predict import ModelPredictor
from src.utils.config import get_config

# Page config
st.set_page_config(
    page_title="Saudi Used Cars Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize
@st.cache_resource
def load_predictor():
    """Load model predictor."""
    try:
        predictor = ModelPredictor()
        predictor.load_model()
        predictor.load_feature_engineer()
        return predictor, None
    except Exception as e:
        return None, str(e)

predictor, error = load_predictor()

# Sidebar
st.sidebar.title("🚗 Saudi Used Cars")
st.sidebar.markdown("### Price Prediction System")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "💰 Price Prediction", "📊 About"]
)

# Main content
if page == "🏠 Home":
    st.title("Saudi Used Cars Price Prediction")
    st.markdown("---")
    
    st.markdown("""
    ### Welcome to the Saudi Used Cars Price Prediction System
    
    This application uses advanced machine learning models to predict used car prices
    in Saudi Arabia based on various features like make, model, year, mileage, and more.
    
    #### Features:
    - 🤖 **Advanced ML Models**: LightGBM, CatBoost, XGBoost, Random Forest
    - 📈 **High Accuracy**: R² > 0.45, MAE < 18,000 SAR
    - 🔍 **Confidence Intervals**: Get price ranges, not just point estimates
    - ⚡ **Fast Predictions**: Real-time price estimation
    
    #### How to Use:
    1. Navigate to **Price Prediction** in the sidebar
    2. Enter your car details
    3. Click **Predict Price**
    4. Get instant price estimation with confidence interval
    
    #### Model Information:
    - **Training Data**: 5,600+ used car listings
    - **Features**: Make, Type, Year, Mileage, Engine Size, and more
    - **Target**: Price in Saudi Riyals (SAR)
    """)
    
    if error:
        st.error(f"⚠️ Model Loading Error: {error}")
    else:
        st.success("✅ Model loaded successfully!")
    
    st.markdown("---")
    st.markdown("**Developed by**: Nurdiansyah | **Version**: 2.0.0")

elif page == "💰 Price Prediction":
    st.title("💰 Car Price Prediction")
    st.markdown("Enter car details to get price prediction")
    st.markdown("---")
    
    if error:
        st.error(f"⚠️ Cannot make predictions: {error}")
    else:
        # Input form
        col1, col2, col3 = st.columns(3)
        
        with col1:
            make = st.selectbox(
                "Make (Manufacturer)",
                ["Toyota", "Hyundai", "Ford", "Nissan", "Honda", "Chevrolet",
                 "GMC", "Mercedes", "BMW", "Lexus", "Kia", "Mazda", "Jeep",
                 "Dodge", "Mitsubishi", "Land Rover", "Audi", "Volkswagen"]
            )
            
            car_type = st.text_input("Type (Model)", "Corolla")
            
            year = st.number_input(
                "Year",
                min_value=1980,
                max_value=2026,
                value=2018,
                step=1
            )
            
            engine_size = st.number_input(
                "Engine Size (L)",
                min_value=1.0,
                max_value=9.0,
                value=1.8,
                step=0.1
            )
        
        with col2:
            region = st.selectbox(
                "Region",
                ["Riyadh", "Jeddah", "Dammam", "Makkah", "Madinah",
                 "Abha", "Taif", "Khobar", "Tabuk", "Buraidah"]
            )
            
            gear_type = st.selectbox(
                "Transmission",
                ["Automatic", "Manual"]
            )
            
            origin = st.selectbox(
                "Origin",
                ["Saudi", "Gulf Arabic", "Other", "American Specs", "European Specs"]
            )
            
            mileage = st.number_input(
                "Mileage (km)",
                min_value=0,
                max_value=500000,
                value=50000,
                step=1000
            )
        
        with col3:
            options = st.selectbox(
                "Options (Trim)",
                ["Full", "Semi Full", "Standard"]
            )
            
            negotiable = st.checkbox("Price Negotiable")
        
        st.markdown("---")
        
        if st.button("🔮 Predict Price", type="primary"):
            # Prepare input
            car_data = {
                "Type": car_type,
                "Region": region,
                "Make": make,
                "Gear_Type": gear_type,
                "Origin": origin,
                "Options": options,
                "Year": year,
                "Engine_Size": engine_size,
                "Mileage": mileage,
                "Negotiable": negotiable
            }
            
            # Make prediction
            with st.spinner("Predicting price..."):
                try:
                    result = predictor.predict_single(car_data)
                    
                    # Display results
                    st.success("✅ Prediction Complete!")
                    
                    # Main prediction
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "Predicted Price",
                            f"{result['predicted_price']:,.0f} SAR",
                            delta=None
                        )
                    
                    with col2:
                        st.metric(
                            "Lower Bound",
                            f"{result['confidence_lower']:,.0f} SAR",
                            delta=None
                        )
                    
                    with col3:
                        st.metric(
                            "Upper Bound",
                            f"{result['confidence_upper']:,.0f} SAR",
                            delta=None
                        )
                    
                    # Visualization
                    fig = go.Figure()
                    
                    fig.add_trace(go.Bar(
                        x=['Lower Bound', 'Predicted Price', 'Upper Bound'],
                        y=[
                            result['confidence_lower'],
                            result['predicted_price'],
                            result['confidence_upper']
                        ],
                        marker_color=['lightblue', 'blue', 'lightblue'],
                        text=[
                            f"{result['confidence_lower']:,.0f}",
                            f"{result['predicted_price']:,.0f}",
                            f"{result['confidence_upper']:,.0f}"
                        ],
                        textposition='auto',
                    ))
                    
                    fig.update_layout(
                        title="Price Prediction with Confidence Interval",
                        yaxis_title="Price (SAR)",
                        showlegend=False,
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Additional info
                    st.info(
                        f"💡 **Interpretation**: The predicted price is **{result['predicted_price']:,.0f} SAR**, "
                        f"with a confidence interval between **{result['confidence_lower']:,.0f}** and "
                        f"**{result['confidence_upper']:,.0f} SAR**."
                    )
                    
                except Exception as e:
                    st.error(f"❌ Prediction failed: {str(e)}")

elif page == "📊 About":
    st.title("📊 About This Project")
    st.markdown("---")
    
    st.markdown("""
    ### Project Overview
    
    This is a **production-grade, full-stack data science project** for predicting
    used car prices in Saudi Arabia. The project demonstrates best practices in:
    
    - **Data Engineering**: Robust ETL pipelines with validation
    - **Feature Engineering**: Advanced feature creation and selection
    - **Machine Learning**: Multiple state-of-the-art algorithms
    - **MLOps**: Model versioning, monitoring, and deployment
    - **Software Engineering**: Clean code, testing, documentation
    
    ### Technical Stack
    
    #### Machine Learning
    - **Algorithms**: LightGBM, CatBoost, XGBoost, Random Forest
    - **Optimization**: Optuna for hyperparameter tuning
    - **Validation**: 5-fold cross-validation
    - **Explainability**: SHAP values for model interpretation
    
    #### Engineering
    - **Backend**: FastAPI for REST API
    - **Frontend**: Streamlit for web dashboard
    - **Data**: Pandas, NumPy, Scikit-learn
    - **Deployment**: Docker containers
    - **Testing**: Pytest with >80% coverage
    
    ### Model Performance
    
    | Metric | Value |
    |--------|-------|
    | R² Score | > 0.45 |
    | MAE | < 18,000 SAR |
    | RMSE | < 24,000 SAR |
    | Training Data | 5,600+ cars |
    
    ### Dataset Features
    
    - **Make**: Car manufacturer (Toyota, BMW, etc.)
    - **Type**: Car model (Corolla, Camry, etc.)
    - **Year**: Manufacturing year
    - **Mileage**: Distance driven (km)
    - **Engine Size**: Engine capacity (liters)
    - **Region**: Location in Saudi Arabia
    - **Gear Type**: Manual or Automatic
    - **Origin**: Market origin
    - **Options**: Trim level
    
    ### Repository
    
    📦 **GitHub**: [Nurdiansyah0/Capstone_3](https://github.com/Nurdiansyah0/Capstone_3)
    
    ### Contact
    
    👨‍💻 **Developer**: Nurdiansyah  
    📧 **Email**: [Your Email]  
    🔗 **LinkedIn**: [Your LinkedIn]
    
    ---
    
    **Version**: 2.0.0 | **Last Updated**: 2026-01-26
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**© 2026 Nurdiansyah**")
st.sidebar.markdown("All rights reserved")
