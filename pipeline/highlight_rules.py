"""
Deterministic, rule-based highlight scoring and detection engine.
ABSOLUTELY NO LLM OR GENERATIVE AI DEPENDENCY.
Evaluates 8 independent linguistic and acoustic signals with configurable weights out of 100.
"""
from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple

@dataclass
class RuleWeights:
    """Configurable weights totaling 100 points."""
    hook_weight: float = 25.0
    interesting_keyword_weight: float = 15.0
    question_weight: float = 15.0
    sentence_completeness_weight: float = 15.0
    speech_density_weight: float = 10.0
    audio_energy_weight: float = 10.0
    story_conclusion_weight: float = 10.0

@dataclass
class SignalBreakdown:
    hook_score: float = 0.0
    keyword_score: float = 0.0
    question_score: float = 0.0
    sentence_completeness_score: float = 0.0
    speech_density_score: float = 0.0
    audio_energy_score: float = 0.0
    story_conclusion_score: float = 0.0
    penalty_deduction: float = 0.0
    final_score: float = 0.0
    reasons: List[str] = field(default_factory=list)
    penalties: List[str] = field(default_factory=list)

class HighlightRuleEngine:
    """
    Deterministic rule-based highlight scorer.
    Analyzes lexical patterns, sentence syntax, speech cadence, and audio acoustic features.
    """

    # A. HOOK PHRASES
    HOOK_PATTERNS = [
        re.compile(r"\b(here is why|here's why)\b", re.IGNORECASE),
        re.compile(r"\b(the biggest mistake|biggest mistake)\b", re.IGNORECASE),
        re.compile(r"\b(you need to know|you have to know)\b", re.IGNORECASE),
        re.compile(r"\b(the secret is|the secret to)\b", re.IGNORECASE),
        re.compile(r"\b(let me explain|let me tell you)\b", re.IGNORECASE),
        re.compile(r"\b(nobody tells you|nobody talks about)\b", re.IGNORECASE),
        re.compile(r"\b(the truth about|the real truth)\b", re.IGNORECASE),
        re.compile(r"\b(stop doing this|never do this)\b", re.IGNORECASE),
        re.compile(r"\b(\d+|five|three|seven|ten)\s+(things|reasons|steps|mistakes|rules)\b", re.IGNORECASE),
        re.compile(r"\b(what happens when|what really happens)\b", re.IGNORECASE),
        re.compile(r"\b(the #1 rule|the number one rule|the one thing)\b", re.IGNORECASE),
        re.compile(r"\b(i realized|i found out|it turns out)\b", re.IGNORECASE),
    ]

    # B. QUESTION STRUCTURES
    QUESTION_PATTERNS = [
        re.compile(r"\b(why does|why do|why is|why are)\b", re.IGNORECASE),
        re.compile(r"\b(how can|how do|how to|how does)\b", re.IGNORECASE),
        re.compile(r"\b(what if|what would happen)\b", re.IGNORECASE),
        re.compile(r"\b(have you ever|did you know)\b", re.IGNORECASE),
        re.compile(r"\b(is it possible|could it be)\b", re.IGNORECASE),
        re.compile(r"\b(who would have thought)\b", re.IGNORECASE),
    ]

    # C. STORYTELLING PHRASES
    STORY_PATTERNS = [
        re.compile(r"\b(one day|at that moment|back then)\b", re.IGNORECASE),
        re.compile(r"\b(the problem was|the challenge was)\b", re.IGNORECASE),
        re.compile(r"\b(suddenly|out of nowhere|all of a sudden)\b", re.IGNORECASE),
        re.compile(r"\b(then i realized|then it hit me)\b", re.IGNORECASE),
        re.compile(r"\b(finally|after years of)\b", re.IGNORECASE),
        re.compile(r"\b(the result was|what happened next)\b", re.IGNORECASE),
    ]

    # D. CONCLUSION PHRASES
    CONCLUSION_PATTERNS = [
        re.compile(r"\b(that is why|that's why)\b", re.IGNORECASE),
        re.compile(r"\b(the main lesson|the biggest takeaway)\b", re.IGNORECASE),
        re.compile(r"\b(in conclusion|to sum it up)\b", re.IGNORECASE),
        re.compile(r"\b(remember this|keep this in mind)\b", re.IGNORECASE),
        re.compile(r"\b(so basically|the bottom line is)\b", re.IGNORECASE),
        re.compile(r"\b(the important thing|the key is)\b", re.IGNORECASE),
    ]

    # INTERESTING & IMPACT KEYWORDS
    INTERESTING_KEYWORDS: Set[str] = {
        "secret", "mistake", "critical", "essential", "game changer", "warning",
        "insane", "shocking", "million", "billion", "money", "freedom", "success",
        "failure", "danger", "trap", "breakthrough", "hack", "proven", "power",
        "unbelievable", "crazy", "transform", "hidden", "truth", "genius", "ruin",
    }

    # FILLER WORDS
    FILLER_WORDS = [
        "um", "uh", "er", "ah", "like", "you know", "literally", "sort of",
        "kind of", "i mean", "basically",
    ]

    # INCOMPLETE OPENING CONJUNCTIONS
    DANGLING_CONJUNCTIONS = {"and", "but", "or", "so", "because", "yet", "nor", "plus"}

    def __init__(self, weights: Optional[RuleWeights] = None):
        self.weights = weights or RuleWeights()

    def evaluate_candidate(
        self,
        transcript_text: str,
        duration: float,
        words_count: int,
        audio_metrics: Optional[Dict[str, float]] = None,
        starts_at_sentence_boundary: bool = True,
        ends_at_sentence_boundary: bool = True,
    ) -> SignalBreakdown:
        """
        Calculates all 8 detection signals, applies penalties, and clamps final score (0 - 100).
        """
        reasons: List[str] = []
        penalties: List[str] = []
        text = transcript_text.strip()
        lower_text = text.lower()
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        first_sentence = sentences[0] if sentences else ""
        first_lower = first_sentence.lower()

        # ----------------------------------------------------
        # Signal A: Hook Detection (0.0 to 1.0)
        # ----------------------------------------------------
        hook_signal = 0.0
        for pattern in self.HOOK_PATTERNS:
            # High reward if hook is in first sentence / opening
            if pattern.search(first_lower):
                hook_signal = 1.0
                match_txt = pattern.search(first_lower).group(0)
                reasons.append(f"Opening hook: '{match_txt.title()}'")
                break
            elif pattern.search(lower_text):
                hook_signal = max(hook_signal, 0.6)
                match_txt = pattern.search(lower_text).group(0)
                reasons.append(f"Curiosity hook: '{match_txt.title()}'")

        # ----------------------------------------------------
        # Signal B: Question Detection (0.0 to 1.0)
        # ----------------------------------------------------
        question_signal = 0.0
        has_q_mark = "?" in first_sentence or "?" in text
        for pattern in self.QUESTION_PATTERNS:
            if pattern.search(first_lower):
                question_signal = 1.0
                match_txt = pattern.search(first_lower).group(0)
                reasons.append(f"Engaging question opening: '{match_txt.capitalize()}'")
                break
            elif pattern.search(lower_text):
                question_signal = max(question_signal, 0.65)
                match_txt = pattern.search(lower_text).group(0)
                reasons.append(f"Internal question: '{match_txt}'")

        if has_q_mark and question_signal == 0.0:
            question_signal = 0.7
            reasons.append("Contains direct question mark")

        # ----------------------------------------------------
        # Signal C & D: Storytelling & Conclusion Signals (0.0 to 1.0)
        # ----------------------------------------------------
        story_signal = 0.0
        for pattern in self.STORY_PATTERNS:
            if pattern.search(lower_text):
                story_signal += 0.5
                match_txt = pattern.search(lower_text).group(0)
                reasons.append(f"Story narrative marker: '{match_txt}'")
                break

        conclusion_signal = 0.0
        for pattern in self.CONCLUSION_PATTERNS:
            if pattern.search(lower_text):
                conclusion_signal += 0.5
                match_txt = pattern.search(lower_text).group(0)
                reasons.append(f"Conclusion statement: '{match_txt}'")
                break

        story_conclusion_combined = min(1.0, story_signal + conclusion_signal)

        # ----------------------------------------------------
        # Signal E: Interesting Keywords (0.0 to 1.0)
        # ----------------------------------------------------
        keyword_hits = 0
        for kw in self.INTERESTING_KEYWORDS:
            if re.search(rf"\b{re.escape(kw)}\b", lower_text):
                keyword_hits += 1

        keyword_signal = min(1.0, keyword_hits * 0.3)
        if keyword_hits >= 2:
            reasons.append(f"High-impact keywords detected ({keyword_hits})")

        # ----------------------------------------------------
        # Signal F: Speech Density (0.0 to 1.0)
        # ----------------------------------------------------
        wps = words_count / max(1.0, duration)
        if 2.2 <= wps <= 3.8:
            density_signal = 1.0
            reasons.append(f"Optimal speech pacing ({wps:.1f} words/sec)")
        elif 1.6 <= wps < 2.2 or 3.8 < wps <= 4.4:
            density_signal = 0.7
        else:
            density_signal = 0.35

        # ----------------------------------------------------
        # Signal G: Audio Analysis & Energy Variation (0.0 to 1.0)
        # ----------------------------------------------------
        audio_signal = 0.5  # neutral baseline if audio metrics not provided
        if audio_metrics:
            silence_ratio = audio_metrics.get("silence_ratio", 0.0)
            energy_variance = audio_metrics.get("energy_variance", 0.0)
            peak_count = audio_metrics.get("peak_count", 0)

            # High dynamic range (variance between 4dB and 15dB) indicates animated speaking
            if 3.5 <= energy_variance <= 14.0 and silence_ratio < 0.20:
                audio_signal = 0.9
                reasons.append("Dynamic vocal energy range")
            elif energy_variance < 2.0:
                audio_signal = 0.3  # flat monotone / hum
            else:
                audio_signal = 0.6

            if peak_count >= 1:
                audio_signal = min(1.0, audio_signal + 0.1)

        # ----------------------------------------------------
        # Signal H: Sentence Completeness (0.0 to 1.0)
        # ----------------------------------------------------
        completeness_signal = 0.0
        if starts_at_sentence_boundary and ends_at_sentence_boundary:
            completeness_signal = 1.0
            reasons.append("Complete standalone sentence boundaries")
        elif starts_at_sentence_boundary or ends_at_sentence_boundary:
            completeness_signal = 0.6
        else:
            completeness_signal = 0.2

        # ----------------------------------------------------
        # PENALTIES
        # ----------------------------------------------------
        penalty = 0.0

        # 1. Excessive Filler Words
        filler_count = 0
        for filler in self.FILLER_WORDS:
            filler_count += len(re.findall(rf"\b{re.escape(filler)}\b", lower_text))

        if filler_count >= 4:
            penalty += 10.0
            penalties.append(f"Excessive filler words ({filler_count} detected)")

        # 2. Incomplete opening with dangling conjunction
        first_token = first_lower.split()[0] if first_lower.split() else ""
        if first_token in self.DANGLING_CONJUNCTIONS:
            penalty += 10.0
            penalties.append(f"Starts mid-thought with conjunction ('{first_token}')")

        # 3. Excessive Silence
        if audio_metrics:
            silence_ratio = audio_metrics.get("silence_ratio", 0.0)
            if silence_ratio > 0.35:
                penalty += 20.0
                penalties.append(f"Excessive silence ({int(silence_ratio * 100)}% of clip)")
            elif silence_ratio > 0.20:
                penalty += 10.0
                penalties.append(f"Moderate silence ({int(silence_ratio * 100)}% of clip)")

        # 4. Too few words
        if words_count < 8:
            penalty += 25.0
            penalties.append("Insufficient spoken words")

        # 5. Repeated transcript fragments (stutter / looping)
        tokens = lower_text.split()
        if len(tokens) >= 6:
            for i in range(len(tokens) - 3):
                trigram = " ".join(tokens[i : i + 3])
                if lower_text.count(trigram) >= 3:
                    penalty += 15.0
                    penalties.append("Repeated phrase loop detected")
                    break

        # ----------------------------------------------------
        # COMPOSITE WEIGHTED SCORE CALCULATION
        # ----------------------------------------------------
        w = self.weights
        hook_sub = hook_signal * w.hook_weight
        kw_sub = keyword_signal * w.interesting_keyword_weight
        q_sub = question_signal * w.question_weight
        comp_sub = completeness_signal * w.sentence_completeness_weight
        density_sub = density_signal * w.speech_density_weight
        audio_sub = audio_signal * w.audio_energy_weight
        story_sub = story_conclusion_combined * w.story_conclusion_weight

        gross_score = (
            hook_sub
            + kw_sub
            + q_sub
            + comp_sub
            + density_sub
            + audio_sub
            + story_sub
        )

        final_score = max(0.0, min(100.0, gross_score - penalty))

        return SignalBreakdown(
            hook_score=round(hook_sub, 2),
            keyword_score=round(kw_sub, 2),
            question_score=round(q_sub, 2),
            sentence_completeness_score=round(comp_sub, 2),
            speech_density_score=round(density_sub, 2),
            audio_energy_score=round(audio_sub, 2),
            story_conclusion_score=round(story_sub, 2),
            penalty_deduction=round(penalty, 2),
            final_score=round(final_score, 2),
            reasons=reasons,
            penalties=penalties,
        )

    @classmethod
    def generate_deterministic_title(cls, transcript_text: str, fallback_index: int = 1) -> str:
        """
        Rule-based, algorithmic title generator.
        DOES NOT USE ANY LLM.
        Extracts opening hook phrase, question, or primary sentence head.
        """
        clean = transcript_text.strip()
        if not clean:
            return f"Highlight Clip #{fallback_index}"

        # 1. Check for question structure
        for pattern in cls.QUESTION_PATTERNS:
            m = pattern.search(clean)
            if m and m.start() < 25:
                # Extract up to punctuation or 7 words
                sub = clean[m.start():]
                sentence = re.split(r"[.!?]", sub)[0].strip()
                words = sentence.split()
                if 3 <= len(words) <= 8:
                    return " ".join(words).title()
                elif len(words) > 8:
                    return " ".join(words[:7]).title() + "..."

        # 2. Check for hook structure
        for pattern in cls.HOOK_PATTERNS:
            m = pattern.search(clean)
            if m and m.start() < 30:
                sub = clean[m.start():]
                sentence = re.split(r"[.!?]", sub)[0].strip()
                words = sentence.split()
                if len(words) >= 3:
                    return " ".join(words[:7]).title()

        # 3. Default: clean first sentence
        first_sentence = re.split(r"[.!?]", clean)[0].strip()
        # Remove non-alphanumeric except spaces
        first_sentence = re.sub(r"[^\w\s]", "", first_sentence).strip()
        words = first_sentence.split()
        if len(words) >= 3:
            return " ".join(words[:6]).title()

        return f"Key Highlight #{fallback_index}"
