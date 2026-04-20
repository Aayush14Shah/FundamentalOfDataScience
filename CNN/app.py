"""
Satellite Imagery Analysis for Geopolitical Monitoring
======================================================
Streamlit dashboard with CNN-based change detection and Folium maps.
Run via: streamlit run app.py
"""

import streamlit as st
import numpy as np
import folium
from streamlit_folium import st_folium
import json
import os
from model import build_cnn, detect_anomalies
from data_utils import load_geotiff, generate_mock_geotiff, extract_patches

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GeoSentinel — Satellite Monitor",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background-color: #0d1117; color: #c9d1d9; }

h1, h2, h3 { font-family: 'Space Mono', monospace; color: #58a6ff; }

.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 6px 0;
}
.metric-value { font-size: 2rem; font-weight: 700; color: #f0883e; font-family: 'Space Mono', monospace; }
.metric-label { font-size: 0.8rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.05em; }

.alert-high   { background: #3d1a1a; border-left: 4px solid #f85149; padding: 10px 14px; border-radius: 4px; }
.alert-medium { background: #2d2a1a; border-left: 4px solid #e3b341; padding: 10px 14px; border-radius: 4px; }
.alert-low    { background: #1a2d1a; border-left: 4px solid #3fb950; padding: 10px 14px; border-radius: 4px; }

.stSelectbox label, .stSlider label { color: #8b949e !important; font-size: 0.85rem !important; }
</style>
""", unsafe_allow_html=True)

# ── Hotspot definitions ───────────────────────────────────────────────────────
HOTSPOTS = {
    "Strait of Hormuz (Persian Gulf)": {
        "lat": 26.5667, "lon": 56.2500,
        "zoom": 8,
        "description": "Critical oil transit chokepoint — ~20% of global petroleum passes here.",
        "category": "Maritime Chokepoint",
        "threat": "Vessel clustering / naval buildup",
    },
    "South China Sea (Spratly Islands)": {
        "lat": 9.8000, "lon": 114.2000,
        "zoom": 7,
        "description": "Disputed maritime territory with accelerating island fortification.",
        "category": "Territorial Dispute",
        "threat": "Infrastructure buildup / airstrip expansion",
    },
    "Strait of Taiwan": {
        "lat": 24.5000, "lon": 120.5000,
        "zoom": 8,
        "description": "High-tension strait separating mainland China and Taiwan.",
        "category": "Maritime Chokepoint",
        "threat": "Naval vessel clustering",
    },
    "Ukraine–Russia Border (Donbas)": {
        "lat": 48.0000, "lon": 38.5000,
        "zoom": 8,
        "description": "Active conflict zone with ongoing infrastructure changes.",
        "category": "Land Border",
        "threat": "Military buildup / resource extraction",
    },
    "Red Sea (Bab-el-Mandeb Strait)": {
        "lat": 12.5833, "lon": 43.4167,
        "zoom": 8,
        "description": "Key shipping lane affected by Houthi maritime disruptions.",
        "category": "Maritime Chokepoint",
        "threat": "Vessel clustering / blockade patterns",
    },
    "Korean DMZ": {
        "lat": 38.3114, "lon": 127.1432,
        "zoom": 9,
        "description": "Demilitarized zone with periodic infrastructure activity.",
        "category": "Treaty Zone",
        "threat": "Unauthorized construction / tunnel detection",
    },
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛰️ GeoSentinel")
    st.markdown("*Satellite Intelligence Dashboard*")
    st.divider()

    selected = st.selectbox(
        "Select Geographic Hotspot",
        list(HOTSPOTS.keys()),
        help="Choose a monitored geopolitical zone"
    )

    info = HOTSPOTS[selected]
    st.markdown(f"**Category:** `{info['category']}`")
    st.markdown(f"**Primary Threat:** {info['threat']}")
    st.markdown(f"*{info['description']}*")
    st.divider()

    st.markdown("#### CNN Detection Settings")
    sensitivity = st.slider("Detection Sensitivity", 0.1, 1.0, 0.5, 0.05,
                            help="Lower = more detections, Higher = fewer false positives")
    patch_size   = st.selectbox("Patch Size (px)", [16, 32, 64], index=1,
                                help="Size of image tiles fed to CNN")
    n_detections = st.slider("Max Detections", 3, 20, 8)

    st.divider()
    run_btn = st.button("▶  Run Analysis", use_container_width=True, type="primary")

# ── Main layout ───────────────────────────────────────────────────────────────
st.markdown(f"# 🛰️ GeoSentinel")
st.markdown(f"### {selected}")

# Display data source status
if "data_type" in st.session_state:
    color = "#3fb950" if st.session_state.data_type == "REAL" else "#e3b341"
    st.markdown(f'<span style="background:{color}; color:white; padding:4px 12px; border-radius:12px; font-size:0.8rem; font-weight:bold;">{st.session_state.data_type} DATA</span>', unsafe_allow_html=True)

col_map, col_stats = st.columns([2, 1])

# ── Session state ─────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None
if "last_hotspot" not in st.session_state:
    st.session_state.last_hotspot = None

# ── Run CNN analysis ──────────────────────────────────────────────────────────
if run_btn or st.session_state.last_hotspot != selected:
    st.session_state.last_hotspot = selected

    with st.spinner("Loading satellite imagery…"):
        tiff_path = f"mock_data/{selected.replace(' ', '_').replace('(','').replace(')','').replace('/','_')}.tif"
        os.makedirs("mock_data", exist_ok=True)

        is_real = os.path.exists(tiff_path)
        if not is_real:
            generate_mock_geotiff(tiff_path, width=256, height=256, bands=3)
        
        st.session_state.data_type = "REAL" if is_real else "SYNTHETIC"
        image_array, meta = load_geotiff(tiff_path)

    with st.spinner("Running CNN inference…"):
        model   = build_cnn(input_shape=(patch_size, patch_size, 3))
        patches = extract_patches(image_array, patch_size=patch_size)
        detections = detect_anomalies(
            model, patches, image_array,
            sensitivity=sensitivity,
            n_detections=n_detections,
            center_lat=info["lat"],
            center_lon=info["lon"],
        )
        st.session_state.results = detections

results = st.session_state.results

# ── Map ───────────────────────────────────────────────────────────────────────
with col_map:
    m = folium.Map(
        location=[info["lat"], info["lon"]],
        zoom_start=info["zoom"],
        tiles="CartoDB dark_matter",
    )

    # Area of interest ring
    folium.Circle(
        location=[info["lat"], info["lon"]],
        radius=50000,
        color="#58a6ff",
        weight=1.5,
        fill=True,
        fill_opacity=0.05,
        tooltip="Monitored Zone",
    ).add_to(m)

    folium.Marker(
        location=[info["lat"], info["lon"]],
        tooltip=selected,
        icon=folium.Icon(color="blue", icon="crosshairs", prefix="fa"),
    ).add_to(m)

    if results:
        severity_colors = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}
        for det in results:
            folium.CircleMarker(
                location=[det["lat"], det["lon"]],
                radius=det["radius"],
                color=severity_colors[det["severity"]],
                fill=True,
                fill_opacity=0.55,
                tooltip=folium.Tooltip(
                    f"<b>{det['label']}</b><br>"
                    f"Confidence: {det['confidence']:.0%}<br>"
                    f"Severity: {det['severity']}"
                ),
                popup=folium.Popup(
                    f"<b>{det['label']}</b><br>"
                    f"Lat: {det['lat']:.4f} | Lon: {det['lon']:.4f}<br>"
                    f"Anomaly Score: {det['score']:.3f}<br>"
                    f"Confidence: {det['confidence']:.0%}",
                    max_width=220,
                ),
            ).add_to(m)

    st_folium(m, width=700, height=480)

# ── Stats panel ───────────────────────────────────────────────────────────────
with col_stats:
    if results:
        high   = sum(1 for d in results if d["severity"] == "HIGH")
        medium = sum(1 for d in results if d["severity"] == "MEDIUM")
        low    = sum(1 for d in results if d["severity"] == "LOW")
        avg_conf = np.mean([d["confidence"] for d in results])

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Detections</div>
            <div class="metric-value">{len(results)}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Avg Confidence</div>
            <div class="metric-value">{avg_conf:.0%}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Severity Breakdown")
        if high:
            st.markdown(f'<div class="alert-high">🔴 HIGH &nbsp;&nbsp; {high} detection{"s" if high>1 else ""}</div>', unsafe_allow_html=True)
        if medium:
            st.markdown(f'<div class="alert-medium">🟡 MEDIUM &nbsp;&nbsp; {medium} detection{"s" if medium>1 else ""}</div>', unsafe_allow_html=True)
        if low:
            st.markdown(f'<div class="alert-low">🟢 LOW &nbsp;&nbsp; {low} detection{"s" if low>1 else ""}</div>', unsafe_allow_html=True)

        st.markdown("#### Detection Log")
        for i, det in enumerate(sorted(results, key=lambda x: x["score"], reverse=True)):
            sev_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}[det["severity"]]
            with st.expander(f"{sev_emoji} {det['label']} ({det['confidence']:.0%})"):
                st.write(f"**Lat/Lon:** {det['lat']:.4f}, {det['lon']:.4f}")
                st.write(f"**Anomaly Score:** `{det['score']:.4f}`")
                st.write(f"**Severity:** {det['severity']}")
    else:
        st.info("Click **▶ Run Analysis** to detect anomalies in the selected region.")

# ── Raw data table ────────────────────────────────────────────────────────────
if results:
    st.divider()
    st.markdown("### 📋 Full Detection Table")
    import pandas as pd
    df = pd.DataFrame(results)[["label", "lat", "lon", "confidence", "score", "severity"]]
    df.columns = ["Label", "Latitude", "Longitude", "Confidence", "Anomaly Score", "Severity"]
    df["Confidence"] = df["Confidence"].map("{:.1%}".format)
    df["Anomaly Score"] = df["Anomaly Score"].map("{:.4f}".format)
    st.dataframe(df, use_container_width=True, hide_index=True)
