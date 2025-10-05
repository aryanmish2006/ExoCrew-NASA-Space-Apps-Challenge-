import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

# --- PAGE CONFIG ---
st.set_page_config(page_title="Exoplanet Hunter", page_icon="🔭", layout="wide")

# --- HELPERS ---
def load_assets(model_path: str, scaler_path: str):
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        explainer = shap.TreeExplainer(model)
        return model, scaler, explainer
    except FileNotFoundError as e:
        st.error(f"Error: asset missing: {e.filename}")
        return None, None, None
    except Exception as e:
        st.error(f"Error loading assets: {e}")
        return None, None, None

def normalize_shap_for_features(raw_shap, feature_names, sample_idx=0, class_idx=None, reduce_method="sum"):
    if isinstance(raw_shap, list):
        idx = class_idx if class_idx is not None else 0
        try:
            arr = np.asarray(raw_shap[idx])
        except Exception:
            arr = np.asarray(raw_shap[0])
    else:
        arr = np.asarray(raw_shap)

    arr = np.squeeze(arr)

    if arr.ndim == 1 and arr.size == len(feature_names):
        return arr

    if arr.ndim == 2:
        r, c = arr.shape
        if c == len(feature_names) and r >= 1:
            return arr[sample_idx]
        if r == len(feature_names) and c == 1:
            return arr.flatten()
        if r == len(feature_names) and c > 1:
            if reduce_method == "sum":
                return arr.sum(axis=1)
            if reduce_method == "mean":
                return arr.mean(axis=1)
            if reduce_method == "abs_sum":
                return np.abs(arr).sum(axis=1)
            return arr.sum(axis=1)
        if r > 1 and c == len(feature_names):
            return arr[sample_idx]

    if arr.ndim == 3:
        a0, a1, a2 = arr.shape
        if a1 == len(feature_names):
            sel = arr[sample_idx]
            if reduce_method == "sum":
                return sel.sum(axis=1)
            if reduce_method == "mean":
                return sel.mean(axis=1)
            if reduce_method == "abs_sum":
                return np.abs(sel).sum(axis=1)
            return sel.sum(axis=1)
        if a0 == 1 and a1 == len(feature_names):
            sel = arr[0]
            if reduce_method == "sum":
                return sel.sum(axis=1)
            if reduce_method == "mean":
                return sel.mean(axis=1)
            if reduce_method == "abs_sum":
                return np.abs(sel).sum(axis=1)
            return sel.sum(axis=1)
        if a0 == len(feature_names):
            rest = arr.reshape(len(feature_names), -1)
            if reduce_method == "sum":
                return rest.sum(axis=1)
            if reduce_method == "mean":
                return rest.mean(axis=1)
            if reduce_method == "abs_sum":
                return np.abs(rest).sum(axis=1)
            return rest.sum(axis=1)

    flat = arr.flatten()
    if flat.size == len(feature_names):
        return flat

    raise ValueError(
        "Cannot align SHAP vector to features."
        f" raw_shap.shape={np.asarray(raw_shap).shape}, squeezed_shape={arr.shape}, "
        f"n_features={len(feature_names)}. Try reduce_method='mean' or 'abs_sum' or inspect explainer output."
    )

def get_readable_label_map(model):
    model_classes = getattr(model, "classes_", None)
    readable_map = {}
    if model_classes is not None:
        for lbl in model_classes:
            s = str(lbl).lower()
            if s in ("0", "0.0") or s.startswith("f") or "false" in s:
                readable_map[lbl] = "False Positive"
            elif s in ("1", "1.0") or s.startswith("c") or "confirm" in s or "planet" in s or "pc" in s:
                readable_map[lbl] = "Confirmed Exoplanet"
            else:
                readable_map[lbl] = f"Class {lbl}"
    else:
        readable_map = {0: "False Positive", 1: "Confirmed Exoplanet"}
    return readable_map

def build_shap_dataframe(shap_vec, feature_names, group_duplicates=False):
    """
    Build a DataFrame with columns:
      - feature: name
      - shap: signed shap value
      - abs_shap: absolute shap
      - orig_idx: original index to preserve ordering
    If group_duplicates is True, exact-name duplicates are summed (signed).
    """
    df = pd.DataFrame({
        "feature": feature_names,
        "shap": np.asarray(shap_vec).astype(float),
    })
    df["abs_shap"] = df["shap"].abs()
    df["orig_idx"] = range(len(df))
    if group_duplicates:
        df = df.groupby("feature", as_index=False).agg({
            "shap": "sum",
            "abs_shap": "sum",
            "orig_idx": "min"
        })
        df = df.sort_values("orig_idx").reset_index(drop=True)
    return df

# --- LOAD MODEL & SCALER ---
MODEL_PATH = "final_exoplanet_model.joblib"
SCALER_PATH = "scaler.joblib"
model, scaler, explainer = load_assets(MODEL_PATH, SCALER_PATH)

# --- MAIN APP UI ---
if model is None or scaler is None or explainer is None:
    st.title("Exoplanet Hunter 🔭")
    st.error("Model, scaler, or SHAP explainer failed to load. Check file paths and model format.")
else:
    st.title("Exoplanet Hunter 🔭")
    st.write("Interpretable Exoplanet Candidate Classification for Research-Grade Insights")
    st.write("---")

    # Sidebar: inputs and controls
    st.sidebar.header("Input Candidate Features")
    feature_labels = {
        "koi_period": ("Orbital Period (days)", 85.512),
        "koi_time0bk": ("Transit Epoch (BJD-2454833)", 135.0),
        "koi_duration": ("Transit Duration (hours)", 2.95),
        "koi_depth": ("Transit Depth (ppm)", 874.8),
        "koi_prad": ("Planetary Radius (Earth radii)", 2.26),
        "koi_teq": ("Equilibrium Temperature (K)", 793.0),
        "koi_insol": ("Insolation Flux (Earth flux)", 93.59),
        "koi_steff": ("Stellar Temperature (K)", 5853.0),
        "koi_slogg": ("Stellar Surface Gravity (log10(cm/s^2))", 4.467),
        "koi_srad": ("Stellar Radius (Solar radii)", 0.927),
        "koi_ror": ("Planet-Star Radius Ratio", 0.02),
    }
    feature_order = list(feature_labels.keys())
    user_inputs = {f: st.sidebar.number_input(label=l, value=v, format="%.6f") for f, (l, v) in feature_labels.items()}

    readable_map = get_readable_label_map(model)
    st.sidebar.markdown("**Model classes mapping:**")
    for k, v in readable_map.items():
        st.sidebar.markdown(f"- **{k}** → **{v}")

    # SHAP reduction and presentation controls
    reduce_method = st.sidebar.selectbox("SHAP extra-axis reduction", options=["sum", "mean", "abs_sum"], index=0)
    group_duplicates = st.sidebar.checkbox("Group exact duplicate feature names", value=False)
    order_by = st.sidebar.selectbox("Order features by", options=["Impact (abs)", "Original order"], index=0)
    st.sidebar.markdown("Use grouping to collapse exact duplicate names; ordering toggles visual sort.")

    # Action
    if st.sidebar.button("Classify Candidate"):
        input_df = pd.DataFrame([user_inputs])[feature_order]
        st.subheader("Input features")
        st.dataframe(input_df.T.rename(columns={0: "value"}))

        # Scale input
        try:
            input_scaled = scaler.transform(input_df)
        except Exception as e:
            st.error(f"Scaling failed: {e}")
            st.stop()

        # Predict
        try:
            pred = model.predict(input_scaled)
            pred_label = pred[0] if hasattr(pred, "__len__") else pred
        except Exception as e:
            st.error(f"Model prediction failed: {e}")
            st.stop()

        # Confidence
        confidence_text = "N/A"
        try:
            proba = model.predict_proba(input_scaled)
            model_classes = getattr(model, "classes_", None)
            if model_classes is not None:
                try:
                    idx = list(model_classes).index(pred_label)
                    confidence = float(proba[0][idx]) * 100
                except Exception:
                    confidence = float(np.max(proba[0])) * 100
            else:
                confidence = float(np.max(proba[0])) * 100
            confidence_text = f"{confidence:.2f}%"
        except Exception:
            confidence_text = "N/A"

        pred_name = readable_map.get(pred_label, f"Class {pred_label}")

        # Results header
        st.header("Prediction Results")
        col1, col2 = st.columns([1, 1])
        with col1:
            st.metric("Predicted Class", pred_name)
            st.metric("Model Confidence", confidence_text)
            if "confirm" in pred_name.lower():
                st.success(f"Result: {pred_name} 🪐")
            elif "false" in pred_name.lower():
                st.error(f"Result: {pred_name} 🚫")
            else:
                st.info(f"Result: {pred_name}")
        with col2:
            st.write("Input Feature Values")
            st.dataframe(pd.DataFrame.from_dict(user_inputs, orient="index", columns=["Value"]))

        st.write("---")
        st.header("Prediction Explanation")
        st.write("Interactive SHAP views: signed contributions, waterfall, absolute impact. Use controls in the sidebar to adjust grouping and ordering.")

        # Compute SHAP
        raw_shap = None
        raw_expected = None
        try:
            raw_shap = explainer.shap_values(input_scaled)
            raw_expected = explainer.expected_value
        except Exception as e:
            st.error(f"explainer.shap_values failed: {e}")
            raw_shap = None

        if raw_shap is None:
            st.info("No SHAP values available for this input. Check model/explainer compatibility.")
        else:
            # Diagnostics
            st.write("Debug: raw_shap.shape =", np.asarray(raw_shap).shape)
            feature_names = input_df.columns.tolist()
            st.write("Debug: n_features =", len(feature_names))

            # Choose class idx if multiclass output
            class_idx = None
            model_classes = getattr(model, "classes_", None)
            if isinstance(raw_shap, list) and model_classes is not None:
                try:
                    class_idx = list(model_classes).index(pred_label)
                except Exception:
                    class_idx = 0

            # Normalize shap to 1D
            try:
                shap_vec = normalize_shap_for_features(raw_shap, feature_names, sample_idx=0, class_idx=class_idx, reduce_method=reduce_method)
            except Exception as e:
                st.error(f"Length of features is not equal to length of shap_values: {e}")
                # fallback unnamed plot
                try:
                    flat = np.asarray(raw_shap).flatten()
                    abs_vals = np.abs(flat)
                    top_k = min(10, abs_vals.size)
                    top_idx = np.argsort(-abs_vals)[:top_k]
                    df_fb = pd.DataFrame({"feature": [f"f{k}" for k in top_idx], "abs_shap": abs_vals[top_idx]})
                    fig_fb = px.bar(df_fb, x="abs_shap", y="feature", orientation="h", labels={"abs_shap": "abs SHAP", "feature": ""}, title="Fallback: top absolute SHAP contributions")
                    st.plotly_chart(fig_fb, use_container_width=True)
                except Exception as e2:
                    st.info(f"No usable fallback plot: {e2}")
                shap_vec = None

            if shap_vec is not None:
                # Resolve base expected value for correct class
                try:
                    if isinstance(raw_expected, (list, tuple, np.ndarray)):
                        ev_arr = np.asarray(raw_expected)
                        if model_classes is not None and pred_label in list(model_classes):
                            ev = float(ev_arr[list(model_classes).index(pred_label)])
                        else:
                            ev = float(ev_arr.flatten()[0])
                    else:
                        ev = float(raw_expected)
                except Exception:
                    ev = 0.0

                # Build df_shap and apply grouping/ordering
                df_shap = build_shap_dataframe(shap_vec, feature_names, group_duplicates=group_duplicates)

                # Preserve original ordering index for "Original order"
                if order_by == "Impact (abs)":
                    df_plot = df_shap.sort_values("abs_shap", ascending=True).reset_index(drop=True)
                    caption_order = "Ordered by absolute impact (descending)"
                else:
                    df_plot = df_shap.sort_values("orig_idx", ascending=True).reset_index(drop=True)
                    caption_order = "Ordered by original feature order"

                # Compute model_output for caption if available
                try:
                    model_output = None
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(input_scaled)
                        if model_classes is not None:
                            try:
                                idx = list(model_classes).index(pred_label)
                                model_output = float(proba[0][idx])
                            except Exception:
                                model_output = float(np.max(proba[0]))
                        else:
                            model_output = float(np.max(proba[0]))
                    else:
                        model_output = float(model.predict(input_scaled)[0])
                except Exception:
                    model_output = None

                # COLLAPSIBLE PARAM PANEL
                with st.expander("Prediction details (base, final, metadata)", expanded=False):
                    params = {
                        "Pred class": str(pred_name),
                        "Confidence": confidence_text,
                        "Base value": f"{ev:.6f}",
                        "Final value (base + sum contributions)": f"{(ev + df_shap['shap'].sum()):.6f}",
                        "SHAP reduction": reduce_method,
                        "Grouped duplicates": str(group_duplicates),
                        "Ordering": order_by
                    }
                    st.write(pd.Series(params).to_frame("value"))

                # 1) Signed contributions bar (interactive)
                fig_signed = px.bar(
                    df_plot,
                    x="shap",
                    y="feature",
                    orientation="h",
                    color="shap",
                    color_continuous_scale="RdBu",
                    labels={"shap": "SHAP value (signed)", "feature": ""},
                    hover_data={"shap": ":.6f", "abs_shap": ":.6f"},
                    title="Signed feature contributions"
                )
                fig_signed.update_layout(margin=dict(l=220, r=20, t=56, b=40), template="simple_white")
                caption_signed = f"Top driver: {df_plot.iloc[-1]['feature']} (abs SHAP={df_plot.iloc[-1]['abs_shap']:.6f}) — {caption_order}"
                st.plotly_chart(fig_signed, use_container_width=True)
                st.caption(caption_signed)

                # 2) Waterfall (Plotly) ordered by absolute impact descending for storytelling
                wf_order = np.argsort(-df_shap["abs_shap"].values)
                wf_features = df_shap.iloc[wf_order]["feature"].tolist()
                wf_contribs = df_shap.iloc[wf_order]["shap"].tolist()
                # Build waterfall measures (all relative then a final total)
                measures = ["relative"] * len(wf_contribs)
                fig_wf = go.Figure(go.Waterfall(
                    name="SHAP",
                    orientation="v",
                    measure=measures,
                    x=wf_features,
                    y=wf_contribs,
                    text=[f"{v:.6f}" for v in wf_contribs],
                    decreasing={"marker": {"color": "blue"}},
                    increasing={"marker": {"color": "red"}}
                ))
                final_value = ev + np.sum(wf_contribs)
                fig_wf.update_layout(
                    title="Waterfall: cumulative contribution (ordered by impact)",
                    showlegend=False,
                    margin=dict(l=40, r=20, t=60, b=40),
                    template="simple_white",
                    annotations=[dict(text=f"Base: {ev:.6f}  •  Final: {final_value:.6f}", x=0.5, xanchor="center", xref="paper", y=1.08, yref="paper", showarrow=False)]
                )
                st.plotly_chart(fig_wf, use_container_width=True)
                st.caption("Waterfall shows how each feature moves the prediction from the base value to the final value.")

                # 3) Absolute-impact chart (improved)
                df_abs = df_plot.copy()
                fig_abs = px.bar(
                    df_abs,
                    x="abs_shap",
                    y="feature",
                    orientation="h",
                    color="shap",
                    color_continuous_scale="RdBu",
                    labels={"abs_shap": "Absolute SHAP value (impact)", "feature": ""},
                    hover_data={"abs_shap": ":.6f", "shap": ":.6f"},
                    title="Feature impact — absolute SHAP values"
                )
                fig_abs.update_layout(margin=dict(l=220, r=20, t=56, b=40), template="simple_white")
                if not df_abs.empty:
                    top_feat = df_abs.iloc[-1]
                    fig_abs.add_annotation(
                        x=top_feat["abs_shap"],
                        y=top_feat["feature"],
                        text=f"Top: {top_feat['feature']} ({top_feat['abs_shap']:.4f})",
                        showarrow=True, arrowhead=2, ax=40, ay=0,
                        font=dict(size=12, color="black"), bgcolor="rgba(255,255,255,0.8)"
                    )
                st.plotly_chart(fig_abs, use_container_width=True)
                st.caption("Absolute impact ranks features by magnitude of influence regardless of sign.")

                # small dataframe of top features for accessibility
                top_n = min(10, len(df_shap))
                st.subheader(f"Top {top_n} features by absolute impact")
                st.dataframe(df_shap.sort_values("abs_shap", ascending=False).head(top_n).reset_index(drop=True))

    st.write("---")
    with st.expander("About This Project"):
        st.write(
            """
            This tool uses a trained model and SHAP to classify exoplanet candidates and explain predictions.
            - Group exact duplicate feature names to collapse identical features; do not group engineered variants.
            - Use the sidebar to switch ordering and SHAP reduction strategy if SHAP returns per-feature vectors.
            - Interactive charts let you hover for exact SHAP values and zoom for detail.
            For a reliable demo, ensure the feature order here matches the order used when training and when fitting the scaler.
            """
        )
