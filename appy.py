import streamlit as st
import os
import json
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import google.generativeai as genai
# Import local modules
from models import InferenceEngine, train_models
from rules import analyze_keywords, fuse_predictions, generate_local_guidance
from logger import log_interaction, get_logs, clear_logs, generate_mock_logs
import styles
# Define page configuration
st.set_page_config(
    page_title="AI Emotion Detection & Learning Support",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Base directory for absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Inject custom CSS
st.markdown(styles.get_custom_css(), unsafe_allow_html=True)
# ----------------------------------------------------
# Resource Caching
# ----------------------------------------------------
@st.cache_resource
def load_inference_engine():
    """Initializes the Inference Engine and trains models if missing."""
    vocab_path = os.path.join(BASE_DIR, "vocab.json")
    if not os.path.exists(vocab_path):
        with st.spinner("🔧 First-time setup: Training PyTorch BiLSTM & Transformer models..."):
            train_models(BASE_DIR)
    return InferenceEngine(BASE_DIR)
# Initialize Inference Engine
engine = load_inference_engine()
# Initialize session state for Gemini API key and inputs
if "gemini_key" not in st.session_state:
    st.session_state.gemini_key = os.environ.get("GEMINI_API_KEY", "")
# ----------------------------------------------------
# Sidebar Controls
# ----------------------------------------------------
st.sidebar.markdown(
    f"""
    <div style="text-align: center; margin-bottom: 20px;">
        <span style="font-size: 3rem;">🔮</span>
        <h3 style="margin-top: 10px; color: #A855F7;">Learning Companion</h3>
        <p style="font-size: 0.85rem; color: #9CA3AF;">Emotion-Aware Study Support</p>
    </div>
    """,
    unsafe_allow_html=True
)
st.sidebar.markdown("---")
# Navigation Menu
menu_selection = st.sidebar.radio(
    "Navigation Menu",
    [
        "🔮 Emotion Detector & Advisor",
        "⚖️ Model Comparison",
        "📊 Analytics Dashboard",
        "⚙️ Platform Configuration"
    ]
)
st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ Runtime Settings")
# Keyword weight slider for Hybrid Model
hybrid_weight = st.sidebar.slider(
    "Keyword Dictionary Weight",
    min_value=0.0,
    max_value=1.0,
    value=0.3,
    step=0.05,
    help="Weight given to dictionary-based keyword matching vs deep learning predictions in Hybrid mode."
)
# Gemini API Integration
st.sidebar.markdown("### 🔑 Gemini Integration")
api_input = st.sidebar.text_input(
    "Gemini API Key",
    value=st.session_state.gemini_key,
    type="password",
    placeholder="AIzaSy...",
    help="Provide your Google Gemini API Key to enable advanced LLM-tailored empathetic guidance."
)
if api_input != st.session_state.gemini_key:
    st.session_state.gemini_key = api_input
# Save API Key in OS Env for this thread
if st.session_state.gemini_key:
    os.environ["GEMINI_API_KEY"] = st.session_state.gemini_key
    genai.configure(api_key=st.session_state.gemini_key)
# ----------------------------------------------------
# Main Layout Routing
# ----------------------------------------------------
# --- PAGE 1: Emotion Detector & Advisor ---
if menu_selection == "🔮 Emotion Detector & Advisor":
    st.markdown('<div class="title-text">Emotion-Aware Learning Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle-text">Transforming study challenges into empathetic, actionable guidance within seconds</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([7, 5])
    
    with col1:
        st.markdown("### 📝 Describe Your Study Challenge")
        st.markdown(
            "Paste or write details about your homework blocker, programming bug, or exam stress below. "
            "Our neural networks will analyze your tone and tailor responses accordingly."
        )
        
        # User input field
        student_input = st.text_area(
            "What's blocking your learning?",
            height=160,
            placeholder="Example: I've been stuck on this recursion bug for five hours straight. My function is crashing and the compiler error makes no sense. I want to give up on this project...",
            key="input_field"
        )
        
        # Action row
        col_btn, col_chk, col_model = st.columns([1.5, 2, 2])
        with col_btn:
            submit_btn = st.button("🚀 Analyze & Guide", use_container_width=True, type="primary")
        with col_chk:
            use_gemini = st.checkbox("Generate with Gemini AI", value=bool(st.session_state.gemini_key))
        with col_model:
            selected_model = st.selectbox(
                "Classification Engine",
                ["Hybrid (NN + Keywords)", "BiLSTM Classifier", "Transformer Model"]
            )
            
        if submit_btn and student_input.strip():
            # 1. Run inference
            with st.spinner("Analyzing emotions & formulating response..."):
                # Latency tracking
                b_scores, b_lat = engine.predict_bilstm(student_input)
                t_scores, t_lat = engine.predict_transformer(student_input)
                kw_scores, kw_counts = analyze_keywords(student_input)
                
                # Model selection mapping
                if selected_model == "BiLSTM Classifier":
                    final_scores = b_scores
                    latency = b_lat
                    model_tag = "BiLSTM"
                elif selected_model == "Transformer Model":
                    final_scores = t_scores
                    latency = t_lat
                    model_tag = "Transformer"
                else: # Hybrid
                    base_scores = b_scores # default base to bilstm
                    # Average the two models for hybrid, then fuse with keywords
                    avg_model_scores = {e: (b_scores[e] + t_scores[e]) / 2 for e in b_scores}
                    final_scores = fuse_predictions(avg_model_scores, kw_scores, keyword_weight=hybrid_weight)
                    latency = (b_lat + t_lat) / 2
                    model_tag = "Hybrid"
                    
                # Determine primary emotion
                sorted_emotions = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
                primary_emotion = sorted_emotions[0][0]
                secondary_emotions = [e for e, s in sorted_emotions[1:] if s > 0.25]
                
                # 2. Response Generation
                gemini_success = False
                guidance_text = ""
                
                if use_gemini:
                    if not st.session_state.gemini_key:
                        st.warning("⚠️ No Gemini API Key found in settings! Falling back to local empathetic engine.")
                    else:
                        try:
                            # Generate response from Gemini
                            distribution_str = ", ".join([f"{e}: {s*100:.1f}%" for e, s in final_scores.items()])
                            prompt = f"""
                            You are an empathetic, expert AI learning coach. The user is a student facing a study challenge, and their emotional state has been classified as follows:
                            {distribution_str}
                            Primary Emotion: {primary_emotion}
                            Secondary Emotions: {", ".join(secondary_emotions) if secondary_emotions else "None"}
                            Student Input: "{student_input}"
                            Provide an emotion-aware, highly personalized learning support response in markdown format. You must structure it into exactly four sections:
                            1. **Empathy & Validation**: Acknowledge their situation and validate their feelings (especially {primary_emotion}).
                            2. **Tailored Tips**: Provide 3 specific, actionable cognitive or learning strategies tailored to their challenge and primary emotional state.
                            3. **Next Steps**: A clear, 3-step action plan to help them make progress right away.
                            4. **Encouragement**: A supportive, warm closing statement.
                            Keep the response concise, constructive, and encouraging.
                            """
                            model = genai.GenerativeModel("gemini-1.5-flash")
                            response = model.generate_content(prompt)
                            guidance_text = response.text
                            gemini_success = True
                        except Exception as e:
                            st.error(f"Gemini API error: {e}. Falling back to local templates.")
                
                # Local Fallback
                if not gemini_success:
                    local_guidance = generate_local_guidance(final_scores)
                    
                    # Convert local dict to clean markdown
                    guidance_text = f"### Empathy & Validation\n{local_guidance['greeting']}\n\n"
                    guidance_text += "### Tailored Tips\n"
                    for tip in local_guidance["tips"]:
                        guidance_text += f"- {tip}\n"
                    guidance_text += "\n### Next Steps\n"
                    for step in local_guidance["steps"]:
                        guidance_text += f"- {step}\n"
                    guidance_text += f"\n### Encouragement\n{local_guidance['encouragement']}"
                
                # Log to CSV
                log_interaction(
                    text_input=student_input,
                    model_type=model_tag,
                    emotion_scores=final_scores,
                    primary_emotion=primary_emotion,
                    latency_ms=latency,
                    has_gemini=gemini_success,
                    log_dir=BASE_DIR
                )
                
                # Store results in session state for stateful re-rendering
                st.session_state.result_text = student_input
                st.session_state.result_scores = final_scores
                st.session_state.result_primary = primary_emotion
                st.session_state.result_secondaries = secondary_emotions
                st.session_state.result_guidance = guidance_text
                st.session_state.result_latency = latency
                st.session_state.result_model = model_tag
                st.session_state.result_gemini = gemini_success
        # Display results if present in session state
        if "result_guidance" in st.session_state and st.session_state.result_text == student_input:
            st.markdown("---")
            st.markdown("### 💬 Advisor Response & Guidance")
            
            gemini_badge = '<span style="background:#4F46E5; color:white; padding:4px 8px; border-radius:4px; font-size:0.75rem; font-weight:600;">GEMINI AI</span>' if st.session_state.result_gemini else '<span style="background:#4B5563; color:white; padding:4px 8px; border-radius:4px; font-size:0.75rem; font-weight:600;">LOCAL ENGINE</span>'
            
            st.markdown(
                f"""
                <div class="response-container">
                    <div style="display:flex; justify-content:space-between; margin-bottom:12px;">
                        <span style="font-weight:500; font-size:0.95rem; color:#A855F7;">Response Generated via:</span>
                        {gemini_badge}
                    </div>
                    {st.session_state.result_guidance}
                </div>
                """,
                unsafe_allow_html=True
            )
            
    with col2:
        st.markdown("### 🧠 Emotion Analysis Breakdown")
        
        if "result_guidance" in st.session_state and st.session_state.result_text == student_input:
            scores = st.session_state.result_scores
            primary = st.session_state.result_primary
            latency = st.session_state.result_latency
            model_used = st.session_state.result_model
            
            # Show Primary Badges
            badges_html = styles.get_emotion_badge(primary)
            for sec in st.session_state.result_secondaries:
                badges_html += styles.get_emotion_badge(sec)
                
            st.markdown(f"**Detected States:** {badges_html}", unsafe_allow_html=True)
            st.markdown(f"**Inference Latency:** `{latency:.2f} ms` | **Engine:** `{model_used}`")
            st.markdown("")
            
            # Render Progress Bars
            # Sort emotions for visual impact
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            for emotion, prob in sorted_scores:
                # Custom progress bars using markdown
                col_name, col_bar = st.columns([1, 3])
                with col_name:
                    st.write(f"**{emotion}**")
                with col_bar:
                    # Render color-specific bar
                    color_map = {
                        "Bored": "#64748B",
                        "Confident": "#10B981",
                        "Confused": "#F59E0B",
                        "Curious": "#8B5CF6",
                        "Frustrated": "#EF4444"
                    }
                    bar_color = color_map.get(emotion, "#3B82F6")
                    pct = prob * 100
                    st.markdown(
                        f"""
                        <div style="background-color: rgba(255,255,255,0.05); border-radius: 6px; width: 100%; height: 18px; margin-top: 4px;">
                            <div style="background: linear-gradient(90deg, {bar_color}dd, {bar_color}); width: {pct}%; height: 100%; border-radius: 6px; text-align: right; padding-right: 8px; box-sizing: border-box; color: white; font-size: 0.75rem; font-weight: 700; line-height: 18px;">
                                {pct:.1f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            
            # Interactive Plotly Radar / Bar Chart for more analysis
            st.markdown("---")
            st.markdown("#### Confidence Radar Profile")
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=[scores[e] for e in ["Bored", "Confident", "Confused", "Curious", "Frustrated"]],
                theta=["Bored", "Confident", "Confused", "Curious", "Frustrated"],
                fill='toself',
                line_color='#8B5CF6',
                fillcolor='rgba(139, 92, 246, 0.25)'
            ))
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1]),
                    angularaxis=dict(tickfont=dict(size=10, color="#E5E7EB"))
                ),
                showlegend=False,
                margin=dict(l=30, r=30, t=20, b=20),
                height=240,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, use_container_width=True)
            
        else:
            st.info("👈 Enter your challenge description and click 'Analyze & Guide' to see the emotional profile.")
            
            # Render descriptive illustration cards
            st.markdown("#### Supported Emotions")
            st.markdown(
                f"""
                <div class="stats-grid">
                    <div style="background:rgba(239, 68, 68, 0.05); border:1px solid rgba(239, 68, 68, 0.15); border-radius:12px; padding:12px; text-align:center;">
                        <span style="font-size:1.5rem;">😤</span><br><b>Frustrated</b>
                        <div style="font-size:0.75rem; color:#9CA3AF; margin-top:4px;">Stuck on bugs, setup, or errors</div>
                    </div>
                    <div style="background:rgba(245, 158, 11, 0.05); border:1px solid rgba(245, 158, 11, 0.15); border-radius:12px; padding:12px; text-align:center;">
                        <span style="font-size:1.5rem;">😕</span><br><b>Confused</b>
                        <div style="font-size:0.75rem; color:#9CA3AF; margin-top:4px;">Lost, unclear syntax/concepts</div>
                    </div>
                    <div style="background:rgba(139, 92, 246, 0.05); border:1px solid rgba(139, 92, 246, 0.15); border-radius:12px; padding:12px; text-align:center;">
                        <span style="font-size:1.5rem;">🤔</span><br><b>Curious</b>
                        <div style="font-size:0.75rem; color:#9CA3AF; margin-top:4px;">Under the hood, optimizing</div>
                    </div>
                </div>
                <div class="stats-grid">
                    <div style="background:rgba(16, 185, 129, 0.05); border:1px solid rgba(16, 185, 129, 0.15); border-radius:12px; padding:12px; text-align:center;">
                        <span style="font-size:1.5rem;">😎</span><br><b>Confident</b>
                        <div style="font-size:0.75rem; color:#9CA3AF; margin-top:4px;">Mastered code, clear solutions</div>
                    </div>
                    <div style="background:rgba(100, 116, 139, 0.05); border:1px solid rgba(100, 116, 139, 0.15); border-radius:12px; padding:12px; text-align:center;">
                        <span style="font-size:1.5rem;">😴</span><br><b>Bored</b>
                        <div style="font-size:0.75rem; color:#9CA3AF; margin-top:4px;">Repetitive study, dry slides</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
# --- PAGE 2: Model Comparison ---
elif menu_selection == "⚖️ Model Comparison":
    st.markdown('<div class="title-text">Model Comparison Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle-text">Compare Deep Learning Architectures (BiLSTM vs. Transformer Attention) Side-by-Side</div>', unsafe_allow_html=True)
    
    st.markdown("### 🔬 Test Sentence Inference")
    compare_input = st.text_input(
        "Enter a test phrase to classify across both models:",
        "I want to explore how pointer indexing works in C, but the error logs are so confusing and it makes me annoyed.",
        key="compare_input"
    )
    
    if compare_input:
        # Run predictions
        b_scores, b_lat = engine.predict_bilstm(compare_input)
        t_scores, t_lat = engine.predict_transformer(compare_input)
        kw_scores, kw_counts = analyze_keywords(compare_input)
        
        # Layout double column
        col1, col2 = st.columns(2)
        
        # BiLSTM Model Card
        with col1:
            st.markdown(
                f"""
                <div class="glass-card" style="border-top: 4px solid #10B981;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h4 style="margin:0; color:#10B981;">🔄 BiLSTM Neural Network</h4>
                        <span style="background:rgba(16,185,129,0.15); color:#10B981; padding:4px 8px; border-radius:4px; font-size:0.75rem; font-weight:700;">RECURRENT MEMORY</span>
                    </div>
                    <p style="font-size:0.85rem; color:#9CA3AF; margin-top:4px; margin-bottom:12px;">Processes sequential words bidirectionally to catch context before and after each word.</p>
                    <p><b>Latency:</b> <code>{b_lat:.2f} ms</code></p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Plotly Bar chart for BiLSTM
            df_b = pd.DataFrame({"Emotion": list(b_scores.keys()), "Probability": list(b_scores.values())})
            fig_b = px.bar(df_b, x="Probability", y="Emotion", orientation='h', 
                           color="Emotion", color_discrete_map={
                               "Bored": "#64748B", "Confident": "#10B981", "Confused": "#F59E0B", 
                               "Curious": "#8B5CF6", "Frustrated": "#EF4444"
                           },
                           range_x=[0, 1])
            fig_b.update_layout(showlegend=False, height=220, margin=dict(l=10, r=10, t=10, b=10),
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Confidence"),
                                yaxis=dict(title=None))
            st.plotly_chart(fig_b, use_container_width=True)
            
        # Transformer Model Card
        with col2:
            st.markdown(
                f"""
                <div class="glass-card" style="border-top: 4px solid #8B5CF6;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h4 style="margin:0; color:#8B5CF6;">🔆 BERT-Style Transformer</h4>
                        <span style="background:rgba(139,92,246,0.15); color:#8B5CF6; padding:4px 8px; border-radius:4px; font-size:0.75rem; font-weight:700;">SELF-ATTENTION</span>
                    </div>
                    <p style="font-size:0.85rem; color:#9CA3AF; margin-top:4px; margin-bottom:12px;">Uses multi-head attention mechanisms to learn parallel semantic relationships across the entire sentence.</p>
                    <p><b>Latency:</b> <code>{t_lat:.2f} ms</code></p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Plotly Bar chart for Transformer
            df_t = pd.DataFrame({"Emotion": list(t_scores.keys()), "Probability": list(t_scores.values())})
            fig_t = px.bar(df_t, x="Probability", y="Emotion", orientation='h',
                           color="Emotion", color_discrete_map={
                               "Bored": "#64748B", "Confident": "#10B981", "Confused": "#F59E0B", 
                               "Curious": "#8B5CF6", "Frustrated": "#EF4444"
                           },
                           range_x=[0, 1])
            fig_t.update_layout(showlegend=False, height=220, margin=dict(l=10, r=10, t=10, b=10),
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Confidence"),
                                yaxis=dict(title=None))
            st.plotly_chart(fig_t, use_container_width=True)
            
        # Comparison summary metrics
        st.markdown("---")
        st.markdown("### 📊 Keyword Match Comparison")
        
        # Display keyword counts if any
        matching_kws = {k: v for k, v in kw_counts.items() if v > 0}
        if matching_kws:
            cols = st.columns(len(matching_kws))
            for i, (emotion, count) in enumerate(matching_kws.items()):
                with cols[i]:
                    st.metric(label=f"'{emotion}' Keywords Found", value=count)
        else:
            st.info("No matching emotional keywords found in the input dictionary. Hybrid model will fall back entirely to neural network weights.")
            
        # Analysis Writeup
        b_max_emotion = max(b_scores, key=b_scores.get)
        t_max_emotion = max(t_scores, key=t_scores.get)
        
        st.markdown("#### 🔬 Architecture Breakdown & Analysis")
        st.markdown(
            f"""
            - **Classification Alignment:** The BiLSTM predicts **{b_max_emotion}** (confidence: `{b_scores[b_max_emotion]*100:.1f}%`) while the Transformer predicts **{t_max_emotion}** (confidence: `{t_scores[t_max_emotion]*100:.1f}%`).
            - **Recurrent vs Attention Dynamics:** The BiLSTM handles sequential ordering by piping words in forward and reverse orders. The Transformer operates on parallel self-attention matrices, meaning it will pick up non-adjacent relational links (e.g., matching 'C language' with 'confusing' even if separated by 10 words).
            - **Performance Metrics:** BiLSTM inference executed in `{b_lat:.2f} ms`, while Transformer executed in `{t_lat:.2f} ms`. Depending on CPU resources, Transformer attention layers are highly parallelizable.
            """
        )
# --- PAGE 3: Analytics Dashboard ---
elif menu_selection == "📊 Analytics Dashboard":
    st.markdown('<div class="title-text">Learning Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle-text">Real-time Student Sentiment Tracking and Model Latency Profiles</div>', unsafe_allow_html=True)
    
    # Load logs
    df = get_logs(BASE_DIR)
    
    # Check if empty, offer mock data loading
    if df.empty or len(df) < 5:
        st.info("📈 Your interaction logs are currently empty. Click below to load mock logs and explore the dashboard visualizations immediately.")
        if st.button("📊 Populate Mock Logs"):
            generate_mock_logs(BASE_DIR, num_records=30)
            st.rerun()
            
    if not df.empty:
        # 1. Metric Cards Grid
        total_interactions = len(df)
        most_freq_emotion = df["PrimaryEmotion"].mode()[0] if not df["PrimaryEmotion"].empty else "N/A"
        avg_latency = df["LatencyMs"].mean()
        gemini_ratio = (df["HasGeminiResponse"].sum() / total_interactions) * 100
        
        st.markdown(
            f"""
            <div class="stats-grid">
                {styles.render_stat_card(total_interactions, "Total Interactions")}
                {styles.render_stat_card(most_freq_emotion, "Top Flagged Emotion")}
                {styles.render_stat_card(f"{avg_latency:.1f} ms", "Avg Neural Latency")}
                {styles.render_stat_card(f"{gemini_ratio:.0f}%", "Gemini Utilize Rate")}
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # 2. Charts
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Overall Emotion Distribution")
            emotion_counts = df["PrimaryEmotion"].value_counts().reset_index()
            emotion_counts.columns = ["Emotion", "Count"]
            
            fig_pie = px.pie(
                emotion_counts, 
                values="Count", 
                names="Emotion",
                color="Emotion",
                color_discrete_map={
                    "Bored": "#64748B", "Confident": "#10B981", "Confused": "#F59E0B", 
                    "Curious": "#8B5CF6", "Frustrated": "#EF4444"
                },
                hole=0.4
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=10, b=10),
                height=300
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col2:
            st.markdown("#### Inference Engine Usage")
            model_counts = df["ModelType"].value_counts().reset_index()
            model_counts.columns = ["Model Type", "Inferences"]
            
            fig_bar = px.bar(
                model_counts, 
                x="Model Type", 
                y="Inferences",
                color="Model Type",
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=20, b=10),
                height=300,
                showlegend=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            
        # Timeline progression
        st.markdown("---")
        st.markdown("#### 📈 Emotion Log Progression Over Time")
        
        # Sort logs by timestamp
        df_time = df.sort_values("Timestamp")
        # Rolling count or simply plotting confidence trends
        fig_time = px.scatter(
            df_time,
            x="Timestamp",
            y="Confidence",
            color="PrimaryEmotion",
            size="LatencyMs",
            hover_data=["TextInput", "ModelType"],
            color_discrete_map={
                "Bored": "#64748B", "Confident": "#10B981", "Confused": "#F59E0B", 
                "Curious": "#8B5CF6", "Frustrated": "#EF4444"
            }
        )
        fig_time.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", range=[0.4, 1.05]),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)")
        )
        st.plotly_chart(fig_time, use_container_width=True)
        
        # 3. Raw Logs Table
        st.markdown("---")
        st.markdown("### 📋 Recent Interactions (Last 10 Records)")
        
        log_display = df.tail(10)[["Timestamp", "TextInput", "ModelType", "PrimaryEmotion", "Confidence", "LatencyMs"]]
        log_display = log_display.sort_values("Timestamp", ascending=False)
        st.dataframe(log_display, use_container_width=True)
        
        # Download button
        csv_data = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Interaction History (CSV)",
            data=csv_data,
            file_name="student_sentiment_history.csv",
            mime="text/csv"
        )
# --- PAGE 4: Platform Configuration ---
elif menu_selection == "⚙️ Platform Configuration":
    st.markdown('<div class="title-text">Platform Configuration</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle-text">Manage models, reset local databases, and explore deep learning architectures</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### ⚙️ Database & Engine Operations")
        st.write("Manage model lifecycles and reset interaction databases.")
        
        # Training button
        st.markdown("#### Model Training")
        st.write("Force a retrain of the PyTorch neural network checkpoints (`bilstm.pt` and `transformer.pt`) on the synthetic student corpus.")
        if st.button("⚙️ Retrain Models Now", type="primary"):
            with st.spinner("Retraining model architectures..."):
                train_models(BASE_DIR)
                # clear cached engine
                load_inference_engine.clear()
                st.success("Successfully retrained and reloaded models!")
                
        st.markdown("---")
        
        # Log clearing button
        st.markdown("#### Database Reset")
        st.write("Wipe the interaction database (`interactions.csv`) to clear all logs. This cannot be undone.")
        if st.button("🗑️ Wipe Interactions Database"):
            clear_logs(BASE_DIR)
            st.success("Database logs wiped successfully.")
            st.rerun()
            
    with col2:
        st.markdown("### 🧬 Architecture Overview")
        st.write("The platform combines recurrent architectures, multi-head attention structures, and rule-based parsing.")
        
        st.markdown(
            """
            <div class="glass-card" style="margin-top:10px;">
                <h4 style="color:#A855F7; margin-top:0;">1. Bidirectional LSTM</h4>
                <p style="font-size:0.9rem; color:#E5E7EB;">
                    Our <b>BiLSTM</b> processes student text from left-to-right and right-to-left, constructing word context embeddings that captures recurrent memory. Best suited for smaller snippets where word order directly indicates sentiment.
                </p>
                <h4 style="color:#A855F7;">2. Custom Attention Transformer</h4>
                <p style="font-size:0.9rem; color:#E5E7EB;">
                    A custom <b>PyTorch Transformer Encoder</b> that acts as a local proxy for BERT-style self-attention models. It calculates multi-head attention grids over vocabulary maps to model remote phrase associations.
                </p>
                <h4 style="color:#A855F7;">3. Keyword Integration (Hybrid)</h4>
                <p style="font-size:0.9rem; color:#E5E7EB;">
                    A rule-based filter that cross-references inputs against specialized dictionaries of study terms (e.g. 'bug', 'lost', 'sleepy'). Blends keyword indices with raw model logits using linear interpolation.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
