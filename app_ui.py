"""
ArvyaX Wellness Recommendation — Streamlit UI
Interactive demo for the ArvyaX ML Internship Assignment.

Run:  streamlit run app_ui.py
Requires the Flask API to be running:  python app_api.py
"""

import streamlit as st
import requests
import json

API_URL = "http://localhost:5000"

# ─── Page config ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ArvyaX Wellness Guide",
    page_icon="🧠",
    layout="centered",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    .metric-row {
        display: flex;
        justify-content: space-around;
        margin: 1rem 0;
    }
    .supportive-msg {
        background: #f0f9ff;
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        font-style: italic;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ─────────────────────────────────────────────────────────────

st.markdown("# 🧠 ArvyaX Wellness Guide")
st.markdown("*From Understanding Humans → To Guiding Them*")
st.markdown("---")

# ─── Sidebar: Context signals ───────────────────────────────────────────

st.sidebar.header("📊 Context Signals")

stress_level = st.sidebar.slider("Stress Level", 1, 5, 3, help="1 = very low, 5 = very high")
energy_level = st.sidebar.slider("Energy Level", 1, 5, 3, help="1 = very low, 5 = very high")
sleep_hours = st.sidebar.slider("Sleep Hours", 3.0, 9.0, 7.0, step=0.5)

time_of_day = st.sidebar.selectbox(
    "Time of Day",
    ['morning', 'afternoon', 'evening', 'night', 'early_morning']
)

previous_mood = st.sidebar.selectbox(
    "Previous Day Mood",
    ['calm', 'focused', 'mixed', 'neutral', 'overwhelmed', 'restless', '(not provided)']
)
if previous_mood == '(not provided)':
    previous_mood = None

# ─── Main input ─────────────────────────────────────────────────────────

st.subheader("📝 Your Reflection")
journal_text = st.text_area(
    "Write a short reflection after your session:",
    placeholder="e.g., The ocean session helped calm my mind, but I still feel a bit restless...",
    height=120,
)

# ─── Predict button ─────────────────────────────────────────────────────

# Emoji map for states
STATE_EMOJI = {
    'calm': '😌',
    'focused': '🎯',
    'neutral': '😐',
    'mixed': '🔀',
    'restless': '😰',
    'overwhelmed': '😵',
}

ACTIVITY_EMOJI = {
    'box_breathing': '🫁',
    'journaling': '📓',
    'grounding': '🌿',
    'deep_work': '💻',
    'yoga': '🧘',
    'sound_therapy': '🎵',
    'light_planning': '📋',
    'rest': '😴',
    'movement': '🏃',
    'pause': '⏸️',
}

if st.button("🔍 Analyze & Recommend", type="primary", use_container_width=True):
    if not journal_text.strip():
        st.error("Please enter a reflection before analyzing.")
    else:
        payload = {
            'journal_text': journal_text,
            'stress_level': stress_level,
            'energy_level': energy_level,
            'time_of_day': time_of_day,
            'sleep_hours': sleep_hours,
        }
        if previous_mood:
            payload['previous_day_mood'] = previous_mood

        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            if resp.status_code == 200:
                result = resp.json()

                # Results
                st.markdown("---")
                st.subheader("📊 Results")

                col1, col2, col3, col4 = st.columns(4)
                state = result['predicted_state']
                col1.metric(
                    "Emotional State",
                    f"{STATE_EMOJI.get(state, '')} {state.capitalize()}"
                )
                col2.metric("Intensity", f"{result['predicted_intensity']} / 5")
                col3.metric("Confidence", f"{result['confidence']:.1%}")
                col4.metric(
                    "Uncertain",
                    "⚠️ Yes" if result['uncertain_flag'] else "✅ No"
                )

                # Recommendation
                st.markdown("---")
                st.subheader("💡 Recommendation")

                activity = result['what_to_do']
                timing = result['when_to_do']

                rcol1, rcol2 = st.columns(2)
                rcol1.markdown(
                    f"**What to do:** {ACTIVITY_EMOJI.get(activity, '•')} "
                    f"**{activity.replace('_', ' ').title()}**"
                )
                rcol2.markdown(
                    f"**When:** ⏰ **{timing.replace('_', ' ').title()}**"
                )

                # Supportive message
                if 'supportive_message' in result:
                    st.markdown("---")
                    st.subheader("💬 For You")
                    st.markdown(
                        f'<div class="supportive-msg">{result["supportive_message"]}</div>',
                        unsafe_allow_html=True,
                    )

                # Uncertainty warning
                if result['uncertain_flag']:
                    st.warning(
                        "⚠️ The model has low confidence in this prediction. "
                        "Consider providing a more detailed reflection or "
                        "adjusting your context signals."
                    )

            else:
                st.error(f"API error: {resp.status_code} — {resp.text}")

        except requests.ConnectionError:
            st.error(
                "Could not connect to the API. "
                "Make sure the Flask server is running: `python app_api.py`"
            )
        except Exception as e:
            st.error(f"An error occurred: {e}")

# ─── Footer ────────────────────────────────────────────────────────────

st.markdown("---")
st.caption("ArvyaX ML Internship Assignment | Team ArvyaX · RevoltronX")
