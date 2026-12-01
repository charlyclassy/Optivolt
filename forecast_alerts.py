"""Display the selected depot's shared saved prediction."""
import streamlit as st
import depot_updates as dep
import forecast_results_store as store


def render(selected=None):
    st.title('System Alerts')
    names = dep.visible_depots()
    if not names:
        st.info('No visible depots. Upload readings or enable UKPN demonstration data.')
        return
    name = selected if selected in names else st.selectbox('Depot', names, key='forecast_alerts.py')
    store.render(name)
