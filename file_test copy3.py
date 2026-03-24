import streamlit as st
import joblib
import pandas as pd
import numpy as np
# Configuración de la página
st.set_page_config(layout="wide")
# Cargar el modelo KMeans
kmeans = joblib.load('kprototypes_model3.pkl')
# Variables numéricas en el orden correcto


# Place your logo at the top-left (sidebar)
st.sidebar.image(r"C:\Users\LPadilla3\OneDrive - SLB\Documents\Fun\DELETE\logo.png", use_container_width=True)



# -----------------------
# 1) Define features
# -----------------------
numeric_features = [
    'EXTREMESURFACETEMPERATURE',
    'CTRLWELLMEASUREDDEPTH',
    'CTRLMAXSURFACEPRESSURE',
    'CTRLMAXFLOWINGTEMPERATURE',
    'CTRLBOTTOMHOLETEMPERATURE',
    'Total Revenue'
]

categorical_options = {
    'Operating Environment': ['LAND', 'OFFSHORE - DEEPWATER', 'OFFSHORE - SHALLOW', 'SWAMP/INLAND WATERS'],
    'OILORSYNTHETICBASEDMUDUSEDINDRILLING': ['No', 'Yes', 'NULL'],
    'Type': ['PRIMARY', 'SIDETRACK', 'MULTILATERAL', 'LATERAL', 'DEEPENING', 'OTHERS'],
    # Show friendly options to users but keep backend values unchanged
    'Drilled For': ['OIL', 'OIL &amp; GAS', 'GAS', 'OTHERS', 'INJECTION'],
    'Deviation Category': ['VERTICAL', 'HORIZONTAL', 'LOW DEVIATION', 'HIGH DEVIATION', 'OTHERS'],
    'ACTIVITYTYPE': ['NULL', 'Construction', 'Workover'],
    'Classfication': ['DEVELOPMENT', 'EXPLORATION', 'APPRAISAL']
}

expected_numeric_order = [
    'EXTREMESURFACETEMPERATURE',
    'CTRLWELLMEASUREDDEPTH',
    'CTRLMAXSURFACEPRESSURE',
    'CTRLMAXFLOWINGTEMPERATURE',
    'CTRLBOTTOMHOLETEMPERATURE',
    'Total Revenue'
]

expected_categorical_order = [
    'Operating Environment',
    'OILORSYNTHETICBASEDMUDUSEDINDRILLING',
    'Type',
    'Drilled For',
    'Deviation Category',
    'ACTIVITYTYPE',
    'Classfication'
]

# -----------------------
# 2) Label map (friendly UI labels)
# -----------------------
label_map = {
    # Numeric
    'EXTREMESURFACETEMPERATURE': 'Extreme Surface Temperature (C°)',
    'CTRLWELLMEASUREDDEPTH': 'Measured Depth (m)',
    'CTRLMAXSURFACEPRESSURE': 'Max Surface Pressure (MPa)',
    'CTRLMAXFLOWINGTEMPERATURE': 'Max Flowing Temperature (C°)',
    'CTRLBOTTOMHOLETEMPERATURE': 'Bottom Hole Temperature (C°)',
    'Total Revenue': 'Total Revenue',
    # Categoricals
    'Operating Environment': 'Operating Environment',
    'OILORSYNTHETICBASEDMUDUSEDINDRILLING': 'Oil/Synthetic Mud Used',
    'Type': 'Well Type',
    'Drilled For': 'Drilled For',
    'Deviation Category': 'Deviation Category',
    'ACTIVITYTYPE': 'Activity Type',
    'Classfication': 'Well Classification'
}

# Optional: map display-friendly option text -> backend value if needed
# Here we only need to fix the HTML entity for users while preserving the backend token.
option_display_map = {
    'Drilled For': {'OIL &amp; GAS': 'OIL & GAS'}  # users see OIL & GAS
}
# Build reverse map (display -> backend value), default is identity
def to_display(feature, val):
    # Return the display replacement if defined
    if feature in option_display_map and val in option_display_map[feature]:
        return option_display_map[feature][val]
    # Replace entities for display if present
    return val.replace('&amp;', '&')

def to_backend(feature, val):
    # Convert display value back to backend (reverse of to_display)
    # Only needed if you changed display text; here we reverse '&' to '&amp;' for the one case.
    if feature == 'Drilled For' and val == 'OIL & GAS':
        return 'OIL &amp; GAS'
    return val

# -----------------------
# 3) Sidebar: capture inputs (friendly labels, stable keys)
# -----------------------
st.sidebar.header("Cluster Information")

user_inputs = {}

# Numeric inputs
for feature in expected_numeric_order:
    label = label_map.get(feature, feature)
    # Use a unique 'key' to avoid collisions if labels repeat elsewhere
    user_inputs[feature] = st.sidebar.number_input(
        label,
        value=0.0,
        key=f"num__{feature}"
    )

# Categorical inputs
for feature in expected_categorical_order:
    label = label_map.get(feature, feature)
    options = categorical_options[feature]
    # Show display-friendly options
    display_options = [to_display(feature, opt) for opt in options]
    selected_display = st.sidebar.selectbox(
        label,
        display_options,
        key=f"cat__{feature}"
    )
    # Convert display value back to backend coding
    selected_backend = to_backend(feature, selected_display)
    user_inputs[feature] = selected_backend

# -----------------------
# 4) Respect the expected order for the row we build
# -----------------------
ordered_inputs = {col: user_inputs[col] for col in (expected_numeric_order + expected_categorical_order)}

# -----------------------
# 5) Build the single-row DataFrame (only once)
# -----------------------
input_df = pd.DataFrame([ordered_inputs])

# -----------------------
# 6) One-hot encode categoricals
# -----------------------
input_encoded = pd.get_dummies(input_df)

# -----------------------
# 7) Align columns with the model (robust to missing dummies)
# -----------------------
# If your kmeans was trained on a fixed set of columns, it should expose feature_names_in_
# For models without that attribute, fallback to the currently produced columns
expected_cols = kmeans.feature_names_in_ if hasattr(kmeans, 'feature_names_in_') else input_encoded.columns

# Add any missing columns with zeros (keeps the same schema as the model)
for col in expected_cols:
    if col not in input_encoded.columns:
        input_encoded[col] = 0

# Reorder to exactly match the model's expected feature order
input_encoded = input_encoded[expected_cols]

# (Optional) You can now safely call: kmeans.predict(input_encoded)

# Reorder numeric and categorical inputs
ordered_inputs = {col: user_inputs[col] for col in expected_numeric_order + expected_categorical_order}

# Convert to DataFrame
input_df = pd.DataFrame([ordered_inputs])

# Convertir a DataFrame
input_df = pd.DataFrame([user_inputs])
categorical_columnsl = [6,7, 8, 9, 10, 11, 12]  # Ajusta según el orden real

# Codificar categóricas
input_encoded = pd.get_dummies(input_df)

# Alinear columnas con las del modelo
expected_cols = kmeans.feature_names_in_ if hasattr(kmeans, 'feature_names_in_') else input_encoded.columns
for col in expected_cols:
    if col not in input_encoded.columns:
        input_encoded[col] = 0
input_encoded = input_encoded[expected_cols]



# Cluster descriptions based on your analysis
cluster_descriptions = {
    0: """**Cluster 0**
- Revenue: Very Low
- Cost of Sales: Very Low
- Operating Margin: Very small
- Technical Characteristics: Depth measurement and extreme surface is very high
""",
    
    1: """**Cluster 1**
- Revenue: Very High
- Cost of Sales: Very High
- Operating Margin: Very High
- Technical Characteristics: Extreme surface is very small; other variables are average
""",
    
    2: """**Cluster 2**
- Revenue: Low
- Cost of Sales: High
- Operating Margin: High
- Technical Characteristics: High flowing temperature and extreme surface temperature
""",
    
    3: """**Cluster 3**
- Revenue: High
- Cost of Sales: High
- Operating Margin: High
- Technical Characteristics: Very high depth measurement and pressure
"""
}

# Mostrar título
st.title("Cluster Prediction")

# Botón para predecir
#if st.button("Cluster Me"):
#    cluster_id =kmeans.predict(input_encoded, categorical=categorical_columnsl)[0]
#    st.success(f"This point belongs to the cluster: {cluster_id}")


if st.button("Cluster Me"):
    cluster_id = kmeans.predict(input_encoded, categorical=categorical_columnsl)[0]
    st.success(f"This point belongs to Cluster: {cluster_id}")
    
    # Show cluster description
    description = cluster_descriptions.get(cluster_id, "No description available for this cluster.")
    st.markdown(description)
#& C:/Users/LPadilla3/AppData/Local/miniconda3/Scripts/streamlit.exe run "c:/Users/LPadilla3/OneDrive - SLB/Documents/BPI/filet_test.py"   