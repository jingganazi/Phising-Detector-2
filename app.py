import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib
from urllib.parse import urlparse

# =========================
# LOAD MODEL
# =========================
model = joblib.load('model_best.pkl')
scaler = joblib.load('scaler.pkl')
selector = joblib.load('selector.pkl')
meta = joblib.load('meta.pkl')

# =========================
# FEATURE EXTRACTION
# =========================
def extract_features(url):

    parsed = urlparse(url)

    features = {}

    features['length_url'] = len(url)
    features['length_hostname'] = len(parsed.netloc)

    features['ip'] = 1 if re.match(r"^\d+\.\d+\.\d+\.\d+$", parsed.netloc) else 0

    features['nb_dots'] = url.count('.')
    features['nb_hyphens'] = url.count('-')
    features['nb_at'] = url.count('@')
    features['nb_qm'] = url.count('?')
    features['nb_and'] = url.count('&')
    features['nb_or'] = url.count('|')
    features['nb_eq'] = url.count('=')
    features['nb_underscore'] = url.count('_')
    features['nb_tilde'] = url.count('~')
    features['nb_percent'] = url.count('%')
    features['nb_slash'] = url.count('/')
    features['nb_star'] = url.count('*')
    features['nb_colon'] = url.count(':')
    features['nb_comma'] = url.count(',')
    features['nb_semicolumn'] = url.count(';')
    features['nb_dollar'] = url.count('$')
    features['nb_space'] = url.count(' ')
    features['nb_www'] = 1 if 'www' in url else 0
    features['nb_com'] = 1 if '.com' in url else 0
    features['https_token'] = 1 if 'https' in url else 0

    return features

# =========================
# UI
# =========================
st.title("🔐 Phishing Website Detection")

url_input = st.text_input(
    "Masukkan URL Website",
    placeholder="https://example.com"
)

if st.button("Deteksi"):

    if url_input == "":
        st.warning("Masukkan URL terlebih dahulu")
    else:

        # ekstrak fitur
        fitur = extract_features(url_input)

        # dataframe
        X_new = pd.DataFrame([fitur])

        # samakan kolom
        for col in meta['num_cols']:
            if col not in X_new.columns:
                X_new[col] = 0

        X_new = X_new[meta['num_cols']]

        # log transform
        for kol in meta['kolom_log']:
            X_new[kol + '_log'] = np.log1p(X_new[kol])

        # final fitur
        X_new = X_new[meta['num_cols_final']]

        # preprocessing
        X_scaled = scaler.transform(X_new)
        X_selected = selector.transform(X_scaled)

        # predict
        pred = model.predict(X_selected)[0]
        proba = model.predict_proba(X_selected)[0]

        # hasil
        if pred == 1:
            st.error("⚠️ Website PHISHING")
        else:
            st.success("✅ Website LEGITIMATE")

        st.write(f"Probabilitas Legitimate : {proba[0]:.4f}")
        st.write(f"Probabilitas Phishing : {proba[1]:.4f}")