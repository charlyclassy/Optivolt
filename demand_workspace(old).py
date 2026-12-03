"""Unified Optivolt demand workspace; delegates modelling to existing modules."""
import html
import streamlit as st
import depot_updates as dep
from forecast_status_cards import render_card

SOURCES = ('Use existing UKPN depot data', 'Upload new depot demand data', 'Update existing depot demand data')


def render(selected=None):
    st.markdown('''<div style="background:linear-gradient(110deg,#173b77,#087e89);padding:19px 24px;border-radius:17px;margin-bottom:12px;box-shadow:0 7px 20px #12345a22">
      <div style="color:white;font-size:29px;font-weight:800;line-height:1.2">⚡ Demand Prediction Workspace</div>
      <div style="color:#e4f7ff;font-size:15px;margin-top:5px">Select data → Prepare → Choose method → Predict</div></div>''',unsafe_allow_html=True)
    st.markdown('### 1 · Select data source')
    source=st.radio('Data source', SOURCES, key='dw_data_source', label_visibility='collapsed')
    names=dep.visible_depots()
    if source != SOURCES[0]:
        # Reuse the existing, tested upload / update and version-control functions.
        # The upload form owns validation, timestamp merging, and explicit model activation.
        st.info('Upload and save the readings below. Uploading does not automatically retrain or replace a saved model.')
        dep.render_upload(default_mode='Add new depot' if source == SOURCES[1] else 'Update existing depot', embedded=True)
        st.divider()
        st.markdown('### 2 · Select a depot for prediction')
    else:
        st.markdown('### 2 · Choose depot and prediction method')
    default = selected if selected in names else (names[0] if names else None)
    if not names:
        st.warning('No depot data is available. Upload a depot dataset first.')
        return
    # Callbacks run before either selector is instantiated on the next run.
    if st.session_state.get('dw_forecast_depot') not in names:
        st.session_state['dw_forecast_depot'] = default
    def _change_depot():
        choice = st.session_state['dw_forecast_depot']
        st.session_state['optivolt_portfolio_selection'] = choice
        st.session_state['current_depot'] = choice
        for key in ('active_uploaded_pipeline', 'active_uploaded_pipeline_depot', '_uploaded_horizon_cache'):
            st.session_state.pop(key, None)
    depot=st.selectbox('Depot',names,key='dw_forecast_depot',on_change=_change_depot)
    # A placeholder lets the panel reflect a forecast saved further down this
    # SAME Streamlit run, rather than showing the pre-generation snapshot.
    consistency_slot = st.empty()
    def _show_consistency(render_phase):
        with consistency_slot.container():
            st.markdown('#### Saved LSTM Forecast · Consistency Check')
            st.caption('Forecast consistency upgrade v1.3 · Shared baseline for Planning, Alerts and Reports')
            try:
                import forecast_results_store as _ov_forecast_store
                _snapshot = _ov_forecast_store.load(depot)
                if _snapshot is None:
                    st.info('No validated saved forecast for this depot. Generate a new LSTM forecast below; it will become the shared reference for Planning, Alerts and Reports.')
                    _status_reader = getattr(_ov_forecast_store, 'last_save_status', None)
                    _save_diagnostics = _status_reader() if callable(_status_reader) else {}
                    if _save_diagnostics.get('detail'):
                        st.warning('Last forecast storage issue: ' + str(_save_diagnostics['detail']))
                else:
                    _series = _snapshot['demand_kw']
                    _reference_reader = getattr(_ov_forecast_store, 'forecast_reference', None)
                    _ref = _reference_reader(_snapshot) if callable(_reference_reader) else None
                    st.markdown("""<style>
                    .st-key-ov_saved_forecast_metrics_initial [data-testid="stMetric"] {background:linear-gradient(145deg,#FBFDFF,#EEF4FC) !important;}
                    .st-key-ov_saved_forecast_metrics_initial [data-testid="stMetricLabel"],
                    .st-key-ov_saved_forecast_metrics_initial [data-testid="stMetricLabel"] * {color:#334155 !important;-webkit-text-fill-color:#334155 !important;opacity:1 !important;}
                    .st-key-ov_saved_forecast_metrics_initial [data-testid="stMetricValue"],
                    .st-key-ov_saved_forecast_metrics_initial [data-testid="stMetricValue"] * {color:#102E54 !important;-webkit-text-fill-color:#102E54 !important;opacity:1 !important;}
                    </style>""".replace("ov_saved_forecast_metrics_initial", f"ov_saved_forecast_metrics_{render_phase}"), unsafe_allow_html=True)
                    with st.container(key=f'ov_saved_forecast_metrics_{render_phase}'):
                        _col1, _col2, _col3 = st.columns(3)
                        _col1.metric('Saved LSTM peak', f'{max(_series):.2f} kW')
                        _current_capacity, _current_warning = dep.configured_thresholds(depot)
                        _col2.metric('Current configured grid limit', f'{_current_capacity:.2f} kW')
                        if float(_snapshot['capacity_kw']) != _current_capacity:
                            st.caption('Saved forecast used a previous capacity setting; regenerate to refresh the shared snapshot.')
                        _col3.metric('Forecast readings', f'{len(_series):,}')
                    render_card('Shared LSTM forecast reference', f'{depot} · {_snapshot["model"]}. This saved prediction is the common baseline for Planning, System Alerts and Reports.', tone='blue', reference=_ref)
                    _status_reader = getattr(_ov_forecast_store, 'last_save_status', None)
                    _save_diagnostics = _status_reader() if callable(_status_reader) else {}
                    _storage = _save_diagnostics.get('storage')
                    if _storage:
                        st.caption(f'Saved in: {_storage}. Local Streamlit storage is not guaranteed to survive an app restart.')
            except (ImportError, OSError, KeyError, TypeError, ValueError) as _forecast_exc:
                st.warning(f'Saved forecast status could not be checked: {_forecast_exc}')
    _show_consistency("initial")
    if source != SOURCES[0]:
        st.caption('After saving a new depot, select it here. Newly uploaded depots need a compatible trained model before forecasting.')
    st.markdown('### 3 · Demand prediction')
    try:
        dep.render_fast_forecast(depot)
        # The save occurs within render_fast_forecast, after the first panel
        # render. Draw it again into the same placeholder on this run.
        _show_consistency("refreshed")
    except Exception as exc:
        st.error(f'Prediction unavailable: {exc}')
