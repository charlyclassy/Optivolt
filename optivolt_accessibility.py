"""Shared presentation rules; does not change widget behaviour."""
def apply_accessibility():
    import streamlit as st
    st.markdown('''<style>
    [data-testid="stAppViewContainer"] [data-testid="stMain"] :is(.stButton,.stFormSubmitButton,.stDownloadButton) button:not(:disabled):not([aria-disabled="true"]),
    [data-testid="stSidebar"] [data-testid="stButton"] button:not(:disabled):not([aria-disabled="true"]) {
      background:#174b85!important;background-image:none!important;border:1px solid #174b85!important;color:#fff!important;-webkit-text-fill-color:#fff!important;opacity:1!important;
    }
    [data-testid="stAppViewContainer"] [data-testid="stMain"] :is(.stButton,.stFormSubmitButton,.stDownloadButton) button:not(:disabled):not([aria-disabled="true"]) *,
    [data-testid="stSidebar"] [data-testid="stButton"] button:not(:disabled):not([aria-disabled="true"]) * {color:#fff!important;-webkit-text-fill-color:#fff!important;opacity:1!important;}
    [data-testid="stAppViewContainer"] [data-testid="stMain"] :is(.stButton,.stFormSubmitButton,.stDownloadButton) button:is(:disabled,[aria-disabled="true"]),
    [data-testid="stSidebar"] [data-testid="stButton"] button:is(:disabled,[aria-disabled="true"]) {background:#e2e8f0!important;background-image:none!important;border:1px solid #94a3b8!important;color:#334155!important;-webkit-text-fill-color:#334155!important;opacity:1!important;}
    [data-testid="stAppViewContainer"] [data-testid="stMain"] :is(.stButton,.stFormSubmitButton,.stDownloadButton) button:is(:disabled,[aria-disabled="true"]) *,
    [data-testid="stSidebar"] [data-testid="stButton"] button:is(:disabled,[aria-disabled="true"]) * {color:#334155!important;-webkit-text-fill-color:#334155!important;opacity:1!important;}
    [data-testid="stMain"] .ov-model-summary.ov-model-summary {background:#eef5fc!important;border:1px solid #b8cce4!important;border-top:4px solid #3478f6!important;color:#17365d!important;}
    [data-testid="stMain"] .ov-model-summary.ov-model-summary * {color:#17365d!important;-webkit-text-fill-color:#17365d!important;}
    [data-testid="stMain"] .ov-model-summary.ov-model-summary > div:nth-child(3) {background:#dce9f8!important;}
    [data-testid="stMain"] .ov-model-summary.ov-model-summary > div:nth-child(4) {color:#854d0e!important;-webkit-text-fill-color:#854d0e!important;}
    </style>''', unsafe_allow_html=True)
