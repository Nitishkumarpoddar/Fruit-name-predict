import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Page Configuration
st.set_page_config(page_title="Fruit Classifier Pro", page_icon="📊", layout="wide")

# 🎨 CUSTOM PREMIUM LIGHT THEME (Soft Mint Green Background)
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background-color: #F4F9F4;
    }
    
    /* Text Color Global Tweak */
    h1, h2, h3, h4, p, span, label {
        color: #1A3020 !important;
    }
    
    /* Input Boxes and Selectboxes Styling */
    .stNumberInput div div input, .stSelectbox div div div {
        background-color: #FFFFFF !important;
        color: #1A3020 !important;
        border: 1px solid #C2D6C2 !important;
        border-radius: 8px !important;
    }
    
    /* Information Box Card */
    .stAlert {
        background-color: #FFFFFF !important;
        border-left: 5px solid #4A90E2 !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

st.title("🍎 Fruit Classification System with Live Prediction Graph")
st.write("Fruit ke features enter kijiye aur live plots ke saath dekhiye model kaise operate kar raha hai!")
st.write("---")

# 2. Saved Files ko Load Karein
@st.cache_resource
def load_models():
    model = joblib.load('fruit_lr_model.joblib')
    scaler = joblib.load('scaler.joblib')
    return model, scaler

try:
    model, scaler = load_models()
except Exception as e:
    st.error("Model ya Scaler file nahi mili! Please check karein.")

# Asli Fruits List (LabelEncoder classes ke exact order mein)
fruits_list = [
    'apple', 'banana', 'blueberry', 'cherry', 'coconut', 'custard apple', 
    'dragon fruit', 'grape', 'guava', 'kiwi', 'lychee', 'mango', 'orange', 
    'papaya', 'pear', 'pineapple', 'plum', 'pomegranate', 'strawberry', 'watermelon'
]

# 3. Layout: Columns (Left mein Inputs, Right mein Live Graphs)
col1, col2 = st.columns([1, 1.3])

with col1:
    st.subheader("⚙️ Input Features")
    
    size = st.number_input("Size (cm):", min_value=1.0, max_value=50.0, value=12.0, step=0.1)
    shape = st.selectbox("Shape:", ["Round", "Oval", "Long"])
    color = st.selectbox("Color:", ["Green", "Orange", "Yellow", "Red", "Purple", "Blue", "Brown", "Pink"])
    taste = st.selectbox("Taste:", ["Sweet", "Tangy", "Sour"])
    
    # 💡 One-Hot Encoding mapping logic matching df_clean structure exactly
    feature_dict = {
        'size (cm)': size,
        'shape_oval': 1 if shape == "Oval" else 0,
        'shape_round': 1 if shape == "Round" else 0,
        'color_brown': 1 if color == "Brown" else 0,
        'color_green': 1 if color == "Green" else 0,
        'color_orange': 1 if color == "Orange" else 0,
        'color_pink': 1 if color == "Pink" else 0,
        'color_purple': 1 if color == "Purple" else 0,
        'color_red': 1 if color == "Red" else 0,
        'color_yellow': 1 if color == "Yellow" else 0,
        'taste_sweet': 1 if taste == "Sweet" else 0,
        'taste_tangy': 1 if taste == "Tangy" else 0
    }
    
    # DataFrame conversion for proper Scaler mapping
    input_df = pd.DataFrame([feature_dict])
    
    st.write("")
    predict_btn = st.button("Predict Fruit 🚀", type="primary")

# 4. Right Column: Graphs aur Live Prediction Distribution
with col2:
    st.subheader("📊 Live Prediction Analysis")
    
    if predict_btn:
        # Step A: Scaling the inputs
        scaled_features = scaler.transform(input_df)
        
        # Step B: Final Prediction
        prediction_encoded = model.predict(scaled_features)[0]
        final_fruit = fruits_list[prediction_encoded]
        
        # Step C: Har fruit ki probability nikalna
        probabilities = model.predict_proba(scaled_features)[0]
        
        prob_df = pd.DataFrame({
            'Fruit': fruits_list,
            'Probability': probabilities
        }).sort_values(by='Probability', ascending=True)
        
        top_5_prob = prob_df.tail(5)
        
        # Result Card Display
        st.success(f"### 🎉 Final Prediction: **{final_fruit.upper()}**")
        st.write("---")
        
        # ---- LIVE GRAPH: Prediction Confidence Barchart ----
        st.write("#### 📈 Model Prediction Confidence (Top 5 Fruits)")
        st.write("Model background mein saare fruits ke options ko evaluate karta hai, ye graph dikha raha hai ki model kis option par kitna sure hai:")
        
        # Light mode ke mutabik matplotlib figure background white kiya gaya hai
        fig, ax = plt.subplots(figsize=(7, 3.5), facecolor='#F4F9F4')
        ax.set_facecolor('#FFFFFF')
        
        bars = ax.barh(top_5_prob['Fruit'], top_5_prob['Probability'], color='#2E7D32') # Forest Green bars
        
        for bar in bars:
            width = bar.get_width()
            if width > 0.005: 
                ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, f'{width*100:.1f}%', 
                        va='center', ha='left', fontsize=10, weight='bold', color='#1A3020')
                
        ax.set_xlim(0, 1.15) 
        ax.set_xlabel("Confidence Score (Probability)", color='#1A3020')
        ax.tick_params(colors='#1A3020')
        sns.despine(left=False, bottom=True, ax=ax) 
        st.pyplot(fig)
        plt.close(fig) 
        
        # ---- EXTRA GRAPH: Size Context ----
        st.write("---")
        st.write("#### 🔹 Size Reference Plot")
        fig2, ax2 = plt.subplots(figsize=(7, 2.5), facecolor='#F4F9F4')
        ax2.set_facecolor('#FFFFFF')
        
        sns.kdeplot(np.random.normal(12, 5, 1000), fill=True, color="#A2D2FF", ax=ax2)
        ax2.axvline(size, color="#D32F2F", linestyle="--", linewidth=2, label=f"Your Input ({size}cm)")
        ax2.set_xlabel("Size (cm)", color='#1A3020')
        ax2.set_ylabel("Density", color='#1A3020')
        ax2.tick_params(colors='#1A3020')
        ax2.legend(facecolor='#FFFFFF', edgecolor='#C2D6C2')
        st.pyplot(fig2)
        plt.close(fig2)
        
    else:
        st.info("👈 Left side mein features fill karke **'Predict Fruit'** par click karein. Aapko live confidence graph yahan dikhayi dega!")