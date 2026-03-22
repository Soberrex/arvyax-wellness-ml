"""
ArvyaX Wellness Recommendation API
Flask-based local API for the ArvyaX ML Internship Assignment.

Exposes endpoints for emotional state prediction, intensity prediction,
decision engine (what_to_do / when_to_do), and uncertainty modeling.
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)

# ─── Configuration ──────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, 'artifacts')
DATA_DIR = os.path.join(BASE_DIR, 'data')

EMOTIONAL_STATES = ['calm', 'focused', 'mixed', 'neutral', 'overwhelmed', 'restless']
ACTIVITIES = [
    'box_breathing', 'journaling', 'grounding', 'deep_work',
    'yoga', 'sound_therapy', 'light_planning', 'rest', 'movement', 'pause'
]
TIMING_OPTIONS = ['now', 'within_15_min', 'later_today', 'tonight', 'tomorrow_morning']

CONFIDENCE_THRESHOLD = 0.60


# ─── Decision Engine ────────────────────────────────────────────────────

# Mapping: emotional_state -> recommended activities
STATE_TO_ACTIVITY = {
    'calm':        ['light_planning', 'journaling', 'deep_work'],
    'focused':     ['deep_work', 'light_planning', 'journaling'],
    'neutral':     ['journaling', 'sound_therapy', 'light_planning'],
    'mixed':       ['grounding', 'journaling', 'pause'],
    'restless':    ['box_breathing', 'grounding', 'movement'],
    'overwhelmed': ['box_breathing', 'rest', 'grounding'],
}

# Mapping: time_of_day -> preferred timing
TIME_TO_TIMING = {
    'early_morning': 'now',
    'morning':       'within_15_min',
    'afternoon':     'within_15_min',
    'evening':       'tonight',
    'night':         'tonight',
}


def decide_what_to_do(predicted_state, intensity, stress, energy):
    """Pick an activity based on predicted state and context signals."""
    candidates = STATE_TO_ACTIVITY.get(predicted_state, ['journaling'])

    if stress >= 4 and energy <= 2:
        return 'rest'
    if stress >= 4:
        return 'box_breathing'
    if energy >= 4 and stress <= 2:
        return candidates[0] if candidates else 'deep_work'

    if intensity >= 4 and predicted_state in ('overwhelmed', 'restless'):
        return 'box_breathing'

    return candidates[0]


def decide_when_to_do(predicted_state, intensity, stress, energy, time_of_day):
    """Pick timing based on urgency signals."""
    if stress >= 4 or intensity >= 4:
        return 'now'

    if predicted_state in ('overwhelmed', 'restless') and intensity >= 3:
        return 'now'

    base_timing = TIME_TO_TIMING.get(time_of_day, 'within_15_min')

    if energy <= 2 and time_of_day in ('evening', 'night'):
        return 'tonight'

    if energy <= 1:
        return 'tomorrow_morning'

    return base_timing


def generate_supportive_message(predicted_state, intensity, what_to_do, when_to_do):
    """Generate a short human-like supportive message."""
    state_phrases = {
        'calm':        "You seem in a calm space right now.",
        'focused':     "It looks like your mind is fairly focused.",
        'neutral':     "You're in a neutral, steady state.",
        'mixed':       "You seem to be feeling a mix of things.",
        'restless':    "You seem a bit restless right now.",
        'overwhelmed': "It looks like things feel a bit overwhelming."
    }

    activity_phrases = {
        'box_breathing':  "Try a short breathing exercise",
        'journaling':     "Consider writing down your thoughts",
        'grounding':      "A quick grounding exercise might help",
        'deep_work':      "This could be a good time for deep work",
        'yoga':           "A gentle yoga session could help",
        'sound_therapy':  "Try listening to some calming sounds",
        'light_planning': "Some light planning could channel your energy",
        'rest':           "Give yourself permission to rest",
        'movement':       "A bit of movement could shift your energy",
        'pause':          "Take a brief pause and check in with yourself"
    }

    timing_phrases = {
        'now':              'right now',
        'within_15_min':    'in the next 15 minutes',
        'later_today':      'later today',
        'tonight':          'this evening',
        'tomorrow_morning': 'tomorrow morning'
    }

    opening = state_phrases.get(predicted_state, "Here's a suggestion for you.")
    action = activity_phrases.get(what_to_do, "Try something that feels right")
    timing = timing_phrases.get(when_to_do, 'when you can')

    if intensity >= 4:
        connector = "Let's slow things down."
    elif intensity <= 2:
        connector = "No rush —"
    else:
        connector = ""

    parts = [opening]
    if connector:
        parts.append(connector)
    parts.append(f"{action} {timing}.")

    return ' '.join(parts)


# ─── Prediction stub ────────────────────────────────────────────────────
# In production, this would load the trained RoBERTa + Fusion model.
# Here we provide a lightweight rule-based fallback for the API demo.

def predict_emotional_state(text, metadata):
    """
    Lightweight rule-based prediction for API demo.
    In production, replace with the trained fusion model.
    """
    text_lower = text.lower()

    # Simple keyword matching as fallback
    keyword_map = {
        'calm':        ['calm', 'peaceful', 'relaxed', 'serene', 'at ease', 'tranquil'],
        'focused':     ['focused', 'locked in', 'productive', 'sharp', 'clear mind', 'engaged'],
        'restless':    ['restless', 'anxious', 'uneasy', 'fidgety', 'agitated', 'on edge'],
        'overwhelmed': ['overwhelmed', 'too much', 'drowning', 'can\'t cope', 'stressed out', 'overloaded'],
        'mixed':       ['mixed', 'confused', 'conflicted', 'torn', 'all over the place', 'up and down'],
        'neutral':     ['okay', 'fine', 'alright', 'not much', 'meh', 'so-so'],
    }

    # Score each state
    scores = {}
    for state, keywords in keyword_map.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        scores[state] = score

    best_state = max(scores, key=scores.get)
    best_score = scores[best_state]

    # If no keywords matched, use metadata heuristics
    if best_score == 0:
        stress = metadata.get('stress_level', 3)
        energy = metadata.get('energy_level', 3)
        if stress >= 4:
            best_state = 'overwhelmed' if energy <= 2 else 'restless'
        elif stress <= 2 and energy >= 4:
            best_state = 'focused'
        elif stress <= 2:
            best_state = 'calm'
        else:
            best_state = 'neutral'

    # Confidence based on signal strength
    total = sum(scores.values())
    if total > 0:
        confidence = round(min(0.5 + (best_score / total) * 0.4, 0.95), 4)
    else:
        confidence = round(0.3 + np.random.uniform(0, 0.2), 4)

    # Intensity heuristic
    stress = metadata.get('stress_level', 3)
    energy = metadata.get('energy_level', 3)
    word_count = len(text.split())

    if best_state in ('overwhelmed', 'restless'):
        intensity = min(5, max(3, stress))
    elif best_state in ('calm', 'focused'):
        intensity = min(4, max(1, 5 - stress))
    else:
        intensity = 3

    uncertain_flag = 1 if confidence < CONFIDENCE_THRESHOLD else 0
    if word_count <= 3:
        uncertain_flag = 1
        confidence = min(confidence, 0.45)

    return {
        'predicted_state': best_state,
        'predicted_intensity': int(intensity),
        'confidence': confidence,
        'uncertain_flag': uncertain_flag,
    }


# ─── API Endpoints ──────────────────────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Full prediction pipeline.
    Expects JSON body:
    {
        "journal_text": "...",
        "stress_level": 3,
        "energy_level": 4,
        "time_of_day": "morning",
        "sleep_hours": 7.0,        (optional)
        "previous_day_mood": "calm" (optional)
    }
    """
    data = request.get_json(force=True)

    journal_text = data.get('journal_text', '')
    if not journal_text.strip():
        return jsonify({'error': 'journal_text is required'}), 400

    stress = int(data.get('stress_level', 3))
    energy = int(data.get('energy_level', 3))
    time_of_day = data.get('time_of_day', 'morning')

    metadata = {
        'stress_level': stress,
        'energy_level': energy,
        'time_of_day': time_of_day,
        'sleep_hours': data.get('sleep_hours'),
        'previous_day_mood': data.get('previous_day_mood'),
    }

    # Step 1: Predict emotional state + intensity
    prediction = predict_emotional_state(journal_text, metadata)

    # Step 2: Decision engine
    what_to_do = decide_what_to_do(
        prediction['predicted_state'],
        prediction['predicted_intensity'],
        stress, energy
    )
    when_to_do = decide_when_to_do(
        prediction['predicted_state'],
        prediction['predicted_intensity'],
        stress, energy, time_of_day
    )

    # Step 3: Supportive message
    message = generate_supportive_message(
        prediction['predicted_state'],
        prediction['predicted_intensity'],
        what_to_do, when_to_do
    )

    result = {
        'predicted_state':     prediction['predicted_state'],
        'predicted_intensity': prediction['predicted_intensity'],
        'confidence':          prediction['confidence'],
        'uncertain_flag':      prediction['uncertain_flag'],
        'what_to_do':          what_to_do,
        'when_to_do':          when_to_do,
        'supportive_message':  message,
    }

    return jsonify(result)


@app.route('/decide', methods=['POST'])
def decide():
    """
    Decision-only endpoint (when you already have predictions).
    Expects JSON: { predicted_state, predicted_intensity, stress_level, energy_level, time_of_day }
    """
    data = request.get_json(force=True)
    state = data.get('predicted_state', 'neutral')
    intensity = int(data.get('predicted_intensity', 3))
    stress = int(data.get('stress_level', 3))
    energy = int(data.get('energy_level', 3))
    time_of_day = data.get('time_of_day', 'morning')

    what = decide_what_to_do(state, intensity, stress, energy)
    when = decide_when_to_do(state, intensity, stress, energy, time_of_day)
    msg = generate_supportive_message(state, intensity, what, when)

    return jsonify({
        'what_to_do': what,
        'when_to_do': when,
        'supportive_message': msg,
    })


if __name__ == '__main__':
    print("Starting ArvyaX Wellness API on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
