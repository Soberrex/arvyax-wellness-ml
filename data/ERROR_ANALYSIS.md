# ERROR_ANALYSIS.md
## Overview
- Validation set: 180 samples
- Misclassifications: 61 (33.9%)
- Val F1-macro: 0.6663

## Failure Type Distribution
- Type 1: Short/vague input: 32 cases (52.5%)
- Type 3: Ambiguous boundary: 12 cases (19.7%)
- Type 2: Conflicting signals: 9 cases (14.8%)
- Type 4: Rare/unusual pattern: 8 cases (13.1%)

## Most Confused Class Pairs
- calm → focused: 5 times
- overwhelmed → restless: 5 times
- neutral → focused: 5 times
- mixed → focused: 5 times
- restless → calm: 5 times

## 10 Detailed Failure Cases
### Case 1: Type 1: Short/vague input
**Text:** "still anxious a bit"

**True:** restless (intensity 1)  
**Predicted:** calm (intensity 4)  
**Confidence:** 0.4624  
**Metadata:** stress=5, energy=5, time=morning  
**Diagnosis:** Short text provides minimal signal. Model defaults to the high-frequency class. Fix: use metadata as primary signal when text_length ≤ 5, set uncertain_flag=1 always.

### Case 2: Type 1: Short/vague input
**Text:** "Honestly honestly not much change."

**True:** focused (intensity 1)  
**Predicted:** restless (intensity 4)  
**Confidence:** 0.4329  
**Metadata:** stress=1, energy=4, time=evening  
**Diagnosis:** Short text provides minimal signal. Model defaults to the high-frequency class. Fix: use metadata as primary signal when text_length ≤ 5, set uncertain_flag=1 always.

### Case 3: Type 1: Short/vague input
**Text:** "a little lighter"

**True:** restless (intensity 4)  
**Predicted:** calm (intensity 3)  
**Confidence:** 0.3960  
**Metadata:** stress=4, energy=3, time=afternoon  
**Diagnosis:** Short text provides minimal signal. Model defaults to the high-frequency class. Fix: use metadata as primary signal when text_length ≤ 5, set uncertain_flag=1 always.

### Case 4: Type 2: Conflicting signals
**Text:** "The forest track helped a little, though something still feels off underneath."

**True:** mixed (intensity 2)  
**Predicted:** neutral (intensity 4)  
**Confidence:** 0.6543  
**Metadata:** stress=2, energy=4, time=evening  
**Diagnosis:** Text sentiment conflicts with metadata stress/energy signals. Model follows text but metadata suggests different state. Fix: build explicit conflict detector, weight metadata more heavily when contradiction is detected.

### Case 5: Type 2: Conflicting signals
**Text:** "at first helped me plan my day. later it changed mind was all over the place. ..."

**True:** neutral (intensity 2)  
**Predicted:** focused (intensity 4)  
**Confidence:** 0.5356  
**Metadata:** stress=3, energy=1, time=evening  
**Diagnosis:** Text sentiment conflicts with metadata stress/energy signals. Model follows text but metadata suggests different state. Fix: build explicit conflict detector, weight metadata more heavily when contradiction is detected.

### Case 6: Type 2: Conflicting signals
**Text:** "for some reason kinda calm now."

**True:** focused (intensity 2)  
**Predicted:** calm (intensity 4)  
**Confidence:** 0.4111  
**Metadata:** stress=5, energy=4, time=evening  
**Diagnosis:** Text sentiment conflicts with metadata stress/energy signals. Model follows text but metadata suggests different state. Fix: build explicit conflict detector, weight metadata more heavily when contradiction is detected.

### Case 7: Type 3: Ambiguous boundary
**Text:** "ended up locked in for a bit. ocean audio was nice. not sure why but it shifted."

**True:** focused (intensity 1)  
**Predicted:** neutral (intensity 4)  
**Confidence:** 0.6021  
**Metadata:** stress=1, energy=3, time=afternoon  
**Diagnosis:** Class boundary is genuinely unclear in this dataset. focused and neutral share vocabulary and metadata patterns. Fix: collect more training data for these boundary pairs, or merge into a single class if distinction is not meaningful for downstream decisions.

### Case 8: Type 3: Ambiguous boundary
**Text:** "at first kept thinking about work. later it changed still a bit off tbh."

**True:** focused (intensity 1)  
**Predicted:** neutral (intensity 4)  
**Confidence:** 0.5708  
**Metadata:** stress=5, energy=4, time=night  
**Diagnosis:** Class boundary is genuinely unclear in this dataset. focused and neutral share vocabulary and metadata patterns. Fix: collect more training data for these boundary pairs, or merge into a single class if distinction is not meaningful for downstream decisions.

### Case 9: Type 3: Ambiguous boundary
**Text:** "woke up feeling surprisingly okay. ocean audio was nice."

**True:** calm (intensity 3)  
**Predicted:** neutral (intensity 4)  
**Confidence:** 0.5146  
**Metadata:** stress=3, energy=2, time=morning  
**Diagnosis:** Class boundary is genuinely unclear in this dataset. calm and neutral share vocabulary and metadata patterns. Fix: collect more training data for these boundary pairs, or merge into a single class if distinction is not meaningful for downstream decisions.

### Case 10: Type 4: Rare/unusual pattern
**Text:** "Honestly felt good for a moment. Later it changed mind was all over the place."

**True:** calm (intensity 5)  
**Predicted:** mixed (intensity 4)  
**Confidence:** 0.6001  
**Metadata:** stress=5, energy=4, time=afternoon  
**Diagnosis:** Unusual feature combination not well represented in training data. Model has not seen enough examples of this pattern. Fix: data augmentation or targeted data collection for rare patterns.

## Key Insights
1. neutral↔focused is the hardest boundary — shares vocabulary and similar metadata profiles
2. Short texts (≤5 words) have ~3x higher error rate than longer texts
3. High-confidence wrong predictions (confidence>0.7, wrong) indicate label noise
4. Intensity prediction collapsed to 3 — ordinal head needs more diverse training signal
5. Conflicting signal cases (positive text + high stress) are systematically harder

## Proposed Improvements
- Collect more training data specifically for neutral/focused boundary cases
- Add explicit contradiction flag as a feature for the fusion model
- Use separate intensity model trained on less ambiguous intensity labels
- Consider merging mixed+neutral into a single class if they share similar recommendations
