import os
import numpy as np
import pandas as pd
import streamlit as st
from Inference import make_predictions
from Utils import play_numpy_frames

# ----------------------- PAGE CONFIG -----------------------
st.set_page_config(page_title="Kink Oscillations Detector", layout="wide")
st.title("Kink Oscillations Detector")

# ----------------------- STYLES -----------------------
st.markdown("""
    <style>
        .highlight-row {
            background-color: #d7f9d7;
            border-radius: 5px;
        }
        .hover-row:hover {
            background-color: #f1f1f1;
        }
        .table-cell {
            padding: 4px 8px;
        }
    </style>
""", unsafe_allow_html=True)

# ----------------------- INPUTS -----------------------
st.text_input("Path to folder with .mp4 files", key="path")
thres = st.sidebar.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)

# ----------------------- DETECTION -----------------------
if st.button("Detect"):
    path = st.session_state.path
    if not path or not os.path.exists(path):
        st.error("Please provide a valid path.")
    else:
        with st.spinner("Running inference..."):
            df = make_predictions(path, thres)
        st.session_state.preds = df

# ----------------------- MAIN CONTENT -----------------------
if "preds" in st.session_state:
    preds = st.session_state.preds
    col_left, col_right = st.columns([2, 3])

    # ----------------------- PREDICTION TABLE -----------------------
    with col_left:
        st.subheader("Predictions")

        # Column widths for table
        col_widths = [4, 2, 2, 1]

        # Ensure selected_row exists in session state
        if "selected_row" not in st.session_state:
            st.session_state.selected_row = None

        # Render header row
        header_cols = st.columns(col_widths)
        header_cols[0].markdown("**File**")
        header_cols[1].markdown("**Confidence**")
        header_cols[2].markdown("**Kink Oscillation**")
        header_cols[3].markdown("**Play**")

        # Render data rows
        for idx, row in preds.iterrows():
            is_selected = st.session_state.selected_row == idx
            row_class = "highlight-row" if is_selected else "hover-row"

            cols = st.columns(col_widths)
            cols[0].markdown(f"<div class='table-cell {row_class}'><b>{row['Files']}</b></div>", unsafe_allow_html=True)
            cols[1].markdown(f"<div class='table-cell {row_class}'>{row['proba']:.3f}</div>", unsafe_allow_html=True)

            color = "green" if row["Kink oscillation"] == "Yes" else "red"
            cols[2].markdown(
                f"<div class='table-cell {row_class}'><span style='color:{color}'>{row['Kink oscillation']}</span></div>",
                unsafe_allow_html=True
            )

            if cols[3].button("▶️", key=f"play_{idx}"):
                # Store current checkbox values
                st.session_state.show_diff = st.session_state.get("show_diff", False)
                st.session_state.show_processed = st.session_state.get("show_processed", False)

                st.session_state.selected_video = row["path"]
                st.session_state.selected_video_short_path = row["Files"]
                st.session_state.selected_row = idx
                st.rerun()

        # CSV download
        csv = preds.drop(columns=["path"]).to_csv(index=False)
        st.download_button("Download data as CSV", data=csv, file_name="predictions.csv", mime="text/csv")

    # ----------------------- VIDEO PREVIEW -----------------------
    with col_right:
        subheader_placeholder = st.empty()
        subheader_placeholder.subheader("Video Preview")

        if "selected_video" in st.session_state:
            raw_video_path = st.session_state.selected_video
            short_path = st.session_state.selected_video_short_path
            subheader_placeholder.subheader(f"Video Preview: {short_path}")

            show_diff = st.checkbox("Show running difference", value=st.session_state.get("show_diff", False), key="show_diff")
            show_processed = st.checkbox("Show processed video", value=st.session_state.get("show_processed", False), key="show_processed")

            # Display videos based on selected options
            if show_diff and show_processed:
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    play_numpy_frames(raw_video_path, label='Raw')
                with col_v2:
                    play_numpy_frames(raw_video_path, label='Differenced', diff=True)

                col_v3, col_v4 = st.columns(2)
                with col_v3:
                    play_numpy_frames(raw_video_path, label='Raw processed', enhance=True)
                with col_v4:
                    play_numpy_frames(raw_video_path, label='Differenced processed', diff=True, enhance=True)

            elif show_diff:
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    play_numpy_frames(raw_video_path, label='Raw')
                with col_v2:
                    play_numpy_frames(raw_video_path, label='Differenced', diff=True)

            elif show_processed:
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    play_numpy_frames(raw_video_path, label='Raw')
                with col_v2:
                    play_numpy_frames(raw_video_path, label='Raw processed', enhance=True)
            else:
                play_numpy_frames(raw_video_path, label='Raw')

        else:
            st.info("Click on a ▶️ button to preview a video.")
