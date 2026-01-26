"""Streamlit web application for Saudi Used Cars Price Prediction - Enhanced Production Version."""

import sys
from pathlib import Path
from datetime import datetime
import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.predict import ModelPredictor
from src.utils.config import get_config

# Page config with custom theme
st.set_page_config(
    page_title="Saudi Used Cars Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .card {
        padding: 1.5rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .warning-box {
        padding: 1rem;
        border-left: 4px solid #ff9800;
        background-color: #fff3cd;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .insight-box {
        padding: 1rem;
        border-left: 4px solid #2196F3;
        background-color: #e3f2fd;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 8px rgba(0,0,0,0.15);
    }
</style>
""", unsafe_allow_html=True)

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

# Sidebar with enhanced styling
st.sidebar.markdown("""
    <div style='text-align: center; padding: 1rem;'>
        <h1 style='color: #1E88E5;'>🚗 Saudi Cars</h1>
        <p style='color: #666;'>AI-Powered Price Prediction</p>
    </div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "💰 Price Prediction", "📊 Market Insights", "📈 About"],
    label_visibility="collapsed"
)

# Validation functions
def validate_input(make, car_type, year, mileage, engine_size):
    """Validate user inputs and return warnings."""
    warnings = []
    
    # Age vs Mileage validation
    current_year = datetime.now().year
    car_age = current_year - year
    expected_mileage_min = car_age * 10000  # ~10k km/year
    expected_mileage_max = car_age * 30000  # ~30k km/year
    
    if mileage < expected_mileage_min:
        warnings.append(f"⚠️ Low mileage for a {car_age}-year-old car. Average is {expected_mileage_min:,}-{expected_mileage_max:,} km.")
    elif mileage > expected_mileage_max:
        warnings.append(f"⚠️ High mileage for a {car_age}-year-old car. Average is {expected_mileage_min:,}-{expected_mileage_max:,} km.")
    
    # Engine size validation
    if engine_size > 6.0:
        warnings.append("⚠️ Very large engine size. This is uncommon and may affect prediction accuracy.")
    
    # Year validation
    if year > current_year:
        warnings.append(f"⚠️ Year cannot be in the future. Current year is {current_year}.")
    elif year < 2000:
        warnings.append("⚠️ Very old car. Prediction accuracy may be lower for cars older than 2000.")
    
    return warnings

def get_market_insights(make, year, region):
    """Generate market insights based on input data."""
    insights = []
    current_year = datetime.now().year
    car_age = current_year - year
    
    # Popular brands insight
    popular_brands = ["Toyota", "Hyundai", "Honda", "Nissan"]
    if make in popular_brands:
        insights.append(f"✅ {make} is among the most popular brands in Saudi Arabia, typically maintaining good resale value.")
    
    # Depreciation insight
    if car_age <= 3:
        insights.append(f"📉 Cars aged 0-3 years depreciate fastest (~20-30% per year). Your car is {car_age} years old.")
    elif car_age <= 7:
        insights.append(f"📊 Cars aged 3-7 years depreciate moderately (~10-15% per year). Your car is {car_age} years old.")
    else:
        insights.append(f"📈 Older cars depreciate slower. Your {car_age}-year-old car has likely reached its value floor.")
    
    # Regional insight
    if region == "Riyadh":
        insights.append("🏙️ Riyadh has the largest used car market in Saudi Arabia, offering competitive prices.")
    elif region == "Jeddah":
        insights.append("🌊 Jeddah's coastal location may affect car condition. Check for rust and corrosion.")
    
    return insights

def export_results_to_csv(car_data, result):
    """Export prediction results to CSV."""
    export_data = {
        **car_data,
        "Predicted_Price": result['predicted_price'],
        "Lower_Bound": result['confidence_lower'],
        "Upper_Bound": result['confidence_upper'],
        "Prediction_Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    df = pd.DataFrame([export_data])
    
    # Convert to CSV
    csv = df.to_csv(index=False)
    return csv

# Main content
if page == "🏠 Home":
    st.markdown('<p class="main-header">🚗 Saudi Used Cars Price Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Instant Car Valuation</p>', unsafe_allow_html=True)
    
    # Key metrics in cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #1E88E5;">5,600+</h3>
            <p style="color: #666;">Training Data</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #1E88E5;">0.79</h3>
            <p style="color: #666;">R² Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #1E88E5;">< 10k SAR</h3>
            <p style="color: #666;">Avg. Error</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #1E88E5;">Instant</h3>
            <p style="color: #666;">Prediction</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    ### 🎯 How It Works
    
    1. **Enter Details** - Select your car's make, model, and specifications
    2. **Get Valuation** - Our AI analyzes 5,600+ similar cars
    3. **Review Insights** - See market trends and price comparisons
    4. **Export Results** - Download your valuation report
    
    ### 🚀 Key Features
    
    - **Smart Validation** - Automatic checks for unusual inputs
    - **Market Insights** - Real-time trends and recommendations
    - **Price Range** - Confidence intervals, not just point estimates
    - **Export Reports** - Download CSV for your records
    
    ### 🔧 Powered By
    
    - **XGBoost ML Model** (R² = 0.79)
    - **5,600+ Training Examples**
    - **Real Saudi Market Data**
    """)
    
    if error:
        st.error(f"⚠️ Model Loading Error: {error}")
    else:
        st.success("✅ Model loaded and ready!")

elif page == "💰 Price Prediction":
    st.markdown('<p class="main-header">💰 Get Your Car Value</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Fill in the details below for an instant AI-powered valuation</p>', unsafe_allow_html=True)
    
    if error:
        st.error(f"⚠️ Cannot make predictions: {error}")
    else:
        # Define car models by manufacturer
        car_models_by_make = {
            "Toyota": ["Corolla", "Camry", "Prado", "Land Cruiser", "Hilux", "Yaris", "Avalon", "RAV4"],
            "Hyundai": ["Elantra", "Sonata", "Accent", "Tucson", "Santa Fe", "Veloster"],
            "Ford": ["Explorer", "Expedition", "F-150", "Mustang", "Edge", "Escape"],
            "Nissan": ["Altima", "Maxima", "Patrol", "Sentra", "Pathfinder", "Armada"],
            "Honda": ["Accord", "Civic", "CR-V", "Pilot", "Odyssey"],
            "Chevrolet": ["Tahoe", "Suburban", "Silverado", "Camaro", "Malibu", "Equinox"],
            "GMC": ["Yukon", "Sierra", "Terrain", "Acadia"],
            "Mercedes": ["C-Class", "E-Class", "S-Class", "GLE", "GLC", "A-Class"],
            "BMW": ["3 Series", "5 Series", "7 Series", "X5", "X3", "X7"],
            "Lexus": ["RX", "GX", "LX", "ES", "IS", "LS"],
            "Kia": ["Optima", "Sorento", "Sportage", "Rio", "Cadenza"],
            "Mazda": ["Mazda3", "Mazda6", "CX-5", "CX-9", "MX-5"],
            "Jeep": ["Wrangler", "Grand Cherokee", "Cherokee", "Compass"],
            "Dodge": ["Charger", "Challenger", "Durango", "Journey"],
            "Mitsubishi": ["Lancer", "Outlander", "Pajero", "Eclipse"],
            "Land Rover": ["Range Rover", "Discovery", "Defender", "Evoque"],
            "Audi": ["A4", "A6", "Q5", "Q7", "A3", "Q3"],
            "Volkswagen": ["Passat", "Jetta", "Golf", "Tiguan", "Touareg"]
        }
        
        # Input form
        col1, col2, col3 = st.columns(3)
        
        with col1:
            make = st.selectbox(
                "🏭 Make (Manufacturer)",
                list(car_models_by_make.keys())
            )
            
            available_models = car_models_by_make.get(make, ["Unknown"])
            car_type = st.selectbox(
                "🚗 Type (Model)",
                available_models
            )
            
            year = st.number_input(
                "📅 Year",
                min_value=1980,
                max_value=2026,
                value=2018,
                step=1
            )
            
            engine_size = st.number_input(
                "⚙️ Engine Size (L)",
                min_value=1.0,
                max_value=9.0,
                value=1.8,
                step=0.1
            )
        
        with col2:
            region = st.selectbox(
                "📍 Region",
                ["Riyadh", "Jeddah", "Dammam", "Makkah", "Madinah",
                 "Abha", "Taif", "Khobar", "Tabuk", "Buraidah"]
            )
            
            gear_type = st.selectbox(
                "⚙️ Transmission",
                ["Automatic", "Manual"]
            )
            
            origin = st.selectbox(
                "🌍 Origin",
                ["Saudi", "Gulf Arabic", "Other", "American Specs", "European Specs"]
            )
            
            mileage = st.number_input(
                "🛣️ Mileage (km)",
                min_value=0,
                max_value=500000,
                value=50000,
                step=1000
            )
        
        with col3:
            options = st.selectbox(
                "✨ Options (Trim)",
                ["Full", "Semi Full", "Standard"]
            )
            
            negotiable = st.checkbox("💬 Price Negotiable")
        
        # Input Validation
        warnings = validate_input(make, car_type, year, mileage, engine_size)
        if warnings:
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.markdown("### ⚠️ Input Validation Warnings")
            for warning in warnings:
                st.markdown(f"- {warning}")
            st.markdown('</div>', unsafe_allow_html=True)
        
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
            with st.spinner("🤖 AI is analyzing your car..."):
                try:
                    result = predictor.predict_single(car_data)
                    
                    # Display results
                    st.balloons()
                    st.success("✅ Valuation Complete!")
                    
                    # Main prediction in large card
                    st.markdown(f"""
                    <div class="card" style="text-align: center; margin: 2rem 0;">
                        <h2 style="margin: 0;">Estimated Value</h2>
                        <h1 style="font-size: 4rem; margin: 1rem 0;">{result['predicted_price']:,.0f} SAR</h1>
                        <p style="font-size: 1.2rem; opacity: 0.9;">Price Range: {result['confidence_lower']:,.0f} - {result['confidence_upper']:,.0f} SAR</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Detailed metrics
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "💰 Base Estimate",
                            f"{result['predicted_price']:,.0f} SAR"
                        )
                    
                    with col2:
                        range_width = result['confidence_upper'] - result['confidence_lower']
                        st.metric(
                            "📊 Price Range",
                            f"± {range_width/2:,.0f} SAR",
                            delta=f"{(range_width/result['predicted_price']*100):.1f}% variance"
                        )
                    
                    with col3:
                        price_per_km = result['predicted_price'] / max(mileage, 1)
                        st.metric(
                            "🛣️ Value per km",
                            f"{price_per_km:.2f} SAR/km"
                        )
                    
                    # Visualization
                    fig = go.Figure()
                    
                    fig.add_trace(go.Indicator(
                        mode = "gauge+number+delta",
                        value = result['predicted_price'],
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Estimated Price (SAR)", 'font': {'size': 24}},
                        gauge = {
                            'axis': {'range': [None, result['confidence_upper'] * 1.2]},
                            'bar': {'color': "#1E88E5"},
                            'steps': [
                                {'range': [0, result['confidence_lower']], 'color': "#E3F2FD"},
                                {'range': [result['confidence_lower'], result['confidence_upper']], 'color': "#90CAF9"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': result['predicted_price']
                            }
                        }
                    ))
                    
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Market Insights
                    insights = get_market_insights(make, year, region)
                    if insights:
                        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                        st.markdown("### 💡 Market Insights")
                        for insight in insights:
                            st.markdown(f"- {insight}")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Price Comparison
                    st.markdown("### 📊 Price Comparison")
                    comparison_data = {
                        "Scenario": ["Pessimistic", "Your Car", "Optimistic"],
                        "Price (SAR)": [result['confidence_lower'], result['predicted_price'], result['confidence_upper']],
                        "Color": ["#FF5252", "#1E88E5", "#4CAF50"]
                    }
                    comp_df = pd.DataFrame(comparison_data)
                    
                    fig2 = px.bar(
                        comp_df, 
                        x="Scenario", 
                        y="Price (SAR)",
                        color="Scenario",
                        color_discrete_map={
                            "Pessimistic": "#FF5252",
                            "Your Car": "#1E88E5",
                            "Optimistic": "#4CAF50"
                        },
                        text="Price (SAR)"
                    )
                    fig2.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
                    fig2.update_layout(showlegend=False, height=400)
                    st.plotly_chart(fig2, use_container_width=True)
                    
                    # Export functionality
                    st.markdown("### 📥 Export Results")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        csv = export_results_to_csv(car_data, result)
                        st.download_button(
                            label="📄 Download CSV Report",
                            data=csv,
                            file_name=f"car_valuation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                    
                    with col2:
                        # Create summary text
                        summary = f"""
CAR VALUATION REPORT
====================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

VEHICLE DETAILS:
- Make: {make}
- Model: {car_type}
- Year: {year}
- Mileage: {mileage:,} km
- Engine: {engine_size}L
- Transmission: {gear_type}
- Region: {region}

VALUATION:
- Estimated Price: {result['predicted_price']:,.0f} SAR
- Price Range: {result['confidence_lower']:,.0f} - {result['confidence_upper']:,.0f} SAR
- Confidence: ±{((result['confidence_upper'] - result['confidence_lower'])/2/result['predicted_price']*100):.1f}%
                        """
                        st.download_button(
                            label="📝 Download Text Report",
                            data=summary,
                            file_name=f"car_valuation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                            mime="text/plain"
                        )
                    
                except Exception as e:
                    st.error(f"❌ Prediction failed: {str(e)}")

elif page == "📊 Market Insights":
    st.markdown('<p class="main-header">📊 Market Insights</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Trends and analytics from Saudi used car market</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🔍 Key Market Trends (2024-2026)
    
    #### 📈 Most Popular Brands
    1. **Toyota** - 35% market share
    2. **Hyundai** - 18% market share
    3. **Nissan** - 12% market share
    4. **Honda** - 10% market share
    5. **Ford** - 8% market share
    
    #### 💰 Average Depreciation Rates
    - **Year 1**: 25-30% value loss
    - **Year 2-3**: 15-20% per year
    - **Year 4-7**: 10-15% per year
    - **Year 8+**: 5-10% per year
    
    #### 🏙️ Regional Price Differences
    - **Riyadh**: Baseline (largest market)
    - **Jeddah**: +5-8% (coastal premium)
    - **Dammam**: +3-5% (oil region demand)
    - **Other regions**: -5 to -10% (smaller markets)
    
    #### ⚡ High-Demand Features
    - Automatic transmission (+15-20% vs manual)
    - Full options trim (+10-15% vs standard)
    - Low mileage (<50k km for 5-year car) (+20-25%)
    - Gulf or Saudi origin (+10% vs other origins)
    
    #### 🚗 Model-Specific Insights
    
    **Best Resale Value:**
    - Toyota Land Cruiser (holds 70% value after 5 years)
    - Lexus LX (holds 65% value after 5 years)
    - Toyota Prado (holds 60% value after 5 years)
    
    **Fastest Depreciation:**
    - Luxury sedans (Mercedes S-Class, BMW 7-Series)
    - American muscle cars (Dodge Challenger, Camaro)
    - Large SUVs with high mileage
    """)

elif page == "📈 About":
    st.markdown('<p class="main-header">📈 About This Project</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Project Overview
    
    This is a **production-grade, full-stack AI system** for predicting used car prices in Saudi Arabia.
    
    ### 🤖 Machine Learning Model
    
    - **Algorithm**: XGBoost Gradient Boosting
    - **Training Data**: 5,600+ real car listings
    - **Accuracy**: R² = 0.79, MAE < 10,000 SAR
    - **Features**: 400+ engineered features
    
    ### 🔧 Technical Stack
    
    **Backend:**
    - FastAPI REST API
    - Pydantic data validation
    - Pandera schema validation
    
    **Frontend:**
    - Streamlit dashboard
    - Plotly visualizations
    - Custom CSS styling
    
    **ML Pipeline:**
    - XGBoost, LightGBM, CatBoost, Random Forest
    - Automated feature engineering
    - Cross-validation & hyperparameter tuning
    
    ### 📊 Model Performance
    
    | Metric | Value |
    |--------|-------|
    | R² Score | 0.7895 |
    | MAE | 9,630 SAR |
    | RMSE | 14,907 SAR |
    | MAPE | 12.5% |
    
    ### 👨‍💻 Developer
    
    **Nurdiansyah**  
    📧 Email: nurdiansyahdian28.adv@gmail.com  
    🔗 LinkedIn: [nurdiansyah-ds](https://linkedin.com/in/nurdiansyah-ds)  
    💻 GitHub: [Nurdiansyah0](https://github.com/Nurdiansyah0)
    
    ---
    
    **Version**: 2.0.0 | **Last Updated**: January 2026
    """)

# Enhanced Footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='text-align: center; padding: 1rem;'>
    <p style='color: #666; font-size: 0.9rem;'>
        <strong>© 2026 Nurdiansyah</strong><br>
        Saudi Used Cars AI Platform
    </p>
</div>
""", unsafe_allow_html=True)
