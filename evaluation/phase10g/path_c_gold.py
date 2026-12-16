"""Updated Path C gold labels for the Phase 10G corrected general-document corpus.

Frozen 10A ``dataset.jsonl`` is left unchanged. These labels were assigned by
reading the corrected chunk texts against the official SEBI / AMFI source pages
(not by reading retrieval scores).
"""

from __future__ import annotations

from typing import Any

# Answer-bearing markers validated against source HTML / Trafilatura text.
ELSS_LOCK_MARKERS = ["three years", "lock-in"]
ELSS_MEANING_MARKERS = ["80%", "equity", "section 80c"]
ELSS_HOW_MARKERS = ["systematic investment plan", "sip"]
ELSS_BENEFITS_MARKERS = ["tax savings", "wealth"]
ELSS_FEATURES_MARKERS = ["equity exposure", "minimum investment"]
# Answer-bearing if the retrieved context contains any of these process cues.
CAS_DOWNLOAD_MARKERS = ["download", "folio", "capital gain", "statement"]
CAS_CAMS_MARKERS = ["cams", "camsonline"]
CAS_KFIN_MARKERS = ["kfintech", "karvy"]

# Corrected chunk ids (validated against extracted bodies).
ELSS_GUIDE = "elss-lock-in:a-guide-to-elss-equity-linked-savings-scheme"
ELSS_MEANING = "elss-lock-in:meaning-of-elss"
ELSS_HOW_0 = "elss-lock-in:how-elss-works:0"
ELSS_HOW_1 = "elss-lock-in:how-elss-works:1"
ELSS_BENEFITS_0 = "elss-lock-in:benefits-of-elss:0"
ELSS_BENEFITS_1 = "elss-lock-in:benefits-of-elss:1"
ELSS_FEATURES_0 = "elss-lock-in:key-features-of-elss:0"
ELSS_FEATURES_1 = "elss-lock-in:key-features-of-elss:1"
CAS_INTRO_0 = "capital-gains-statement:how-to-get-capital-gain-statement-for-mutual-funds:0"
CAS_INTRO_1 = "capital-gains-statement:how-to-get-capital-gain-statement-for-mutual-funds:1"
CAS_AMC = "capital-gains-statement:mutual-fund-houses"
CAS_CAMS_0 = "capital-gains-statement:cams-portal:0"
CAS_CAMS_1 = "capital-gains-statement:cams-portal:1"
CAS_KFIN_0 = "capital-gains-statement:kfintech-portal:0"
CAS_KFIN_1 = "capital-gains-statement:kfintech-portal:1"
CAS_ONLINE_0 = "capital-gains-statement:online-platforms:0"
CAS_ONLINE_1 = "capital-gains-statement:online-platforms:1"

ELSS_LOCK_CHUNKS = [ELSS_MEANING, ELSS_HOW_0]
CAS_DOWNLOAD_CHUNKS = [
    CAS_INTRO_0,
    CAS_INTRO_1,
    CAS_AMC,
    CAS_CAMS_0,
    CAS_CAMS_1,
    CAS_KFIN_0,
    CAS_KFIN_1,
    CAS_ONLINE_0,
    CAS_ONLINE_1,
]


def path_c_cases() -> list[dict[str, Any]]:
    """Path C questions from the frozen 10A set with corrected gold + markers."""
    return [
        {
            "id": "GD01",
            "question": "What is the ELSS lock-in period?",
            "expected_intent": "factual",
            "expected_target": "elss_lock_in",
            "doc_id": "elss-lock-in",
            "relevant_chunk_ids": ELSS_LOCK_CHUNKS,
            "answer_markers": ELSS_LOCK_MARKERS,
            "notes": "Lock-in duration appears in Meaning and How ELSS Works bodies.",
        },
        {
            "id": "GD02",
            "question": "What is the meaning of ELSS?",
            "expected_intent": "factual",
            "expected_target": "elss_lock_in",
            "doc_id": "elss-lock-in",
            "relevant_chunk_ids": [ELSS_MEANING],
            "answer_markers": ELSS_MEANING_MARKERS,
        },
        {
            "id": "GD03",
            "question": "How does ELSS work?",
            "expected_intent": "factual",
            "expected_target": "elss_lock_in",
            "doc_id": "elss-lock-in",
            # Meaning / guide also explain the mechanism; How-ELSS-Works is primary.
            "relevant_chunk_ids": [ELSS_HOW_0, ELSS_HOW_1, ELSS_MEANING, ELSS_GUIDE],
            "answer_markers": ["lock-in", "equity", "section 80c"],
            "answer_markers_mode": "any",
            "notes": (
                "Primary section is How ELSS Works; Meaning and Guide also "
                "answer-bear the mechanism on the SEBI page."
            ),
        },
        {
            "id": "GD04",
            "question": "What are the benefits of ELSS?",
            "expected_intent": "factual",
            "expected_target": "elss_lock_in",
            "doc_id": "elss-lock-in",
            "relevant_chunk_ids": [ELSS_BENEFITS_0, ELSS_BENEFITS_1],
            "answer_markers": ELSS_BENEFITS_MARKERS,
        },
        {
            "id": "GD05",
            "question": "What are the key features of ELSS?",
            "expected_intent": "factual",
            "expected_target": "elss_lock_in",
            "doc_id": "elss-lock-in",
            "relevant_chunk_ids": [ELSS_FEATURES_0, ELSS_FEATURES_1],
            "answer_markers": ELSS_FEATURES_MARKERS,
        },
        {
            "id": "GD06",
            "question": "Where is the guide to ELSS?",
            "expected_intent": "factual",
            "expected_target": "elss_lock_in",
            "doc_id": "elss-lock-in",
            "relevant_chunk_ids": [ELSS_GUIDE],
            "answer_markers": ["equity-linked savings scheme", "section 80c"],
        },
        {
            "id": "GD07",
            "question": "How long is the lock-in for an equity linked savings scheme?",
            "expected_intent": "factual",
            "expected_target": "elss_lock_in",
            "doc_id": "elss-lock-in",
            "relevant_chunk_ids": ELSS_LOCK_CHUNKS,
            "answer_markers": ELSS_LOCK_MARKERS,
        },
        {
            "id": "GD08",
            "question": "How do I download a capital gains statement?",
            "expected_intent": "factual",
            "expected_target": "statements",
            "doc_id": "capital-gains-statement",
            "relevant_chunk_ids": CAS_DOWNLOAD_CHUNKS,
            "answer_markers": CAS_DOWNLOAD_MARKERS,
            "answer_markers_mode": "any",
        },
        {
            "id": "GD09",
            "question": "How do I get a capital gain statement?",
            "expected_intent": "factual",
            "expected_target": "statements",
            "doc_id": "capital-gains-statement",
            "relevant_chunk_ids": CAS_DOWNLOAD_CHUNKS,
            "answer_markers": CAS_DOWNLOAD_MARKERS,
            "answer_markers_mode": "any",
        },
        {
            "id": "GD10",
            "question": "Where can I find the capital gains calculators?",
            "expected_intent": "factual",
            "expected_target": "statements",
            "doc_id": "capital-gains-statement",
            "relevant_chunk_ids": [],
            "answer_markers": [],
            "notes": (
                "Calculators was sidebar chrome removed from the corrected corpus. "
                "No answer-bearing chunk remains for this question."
            ),
        },
        {
            "id": "GD11",
            "question": "What related articles are listed for the capital gains statement?",
            "expected_intent": "factual",
            "expected_target": "statements",
            "doc_id": "capital-gains-statement",
            "relevant_chunk_ids": [],
            "answer_markers": [],
            "notes": "Related Articles sidebar chrome removed from the corrected corpus.",
        },
        {
            "id": "GD12",
            "question": "How do I do a CAS download?",
            "expected_intent": "factual",
            "expected_target": "statements",
            "doc_id": "capital-gains-statement",
            "relevant_chunk_ids": CAS_DOWNLOAD_CHUNKS,
            "answer_markers": CAS_DOWNLOAD_MARKERS + CAS_CAMS_MARKERS,
            "answer_markers_mode": "any",
        },
        {
            "id": "GD13",
            "question": "Explain the equity linked savings scheme.",
            "expected_intent": "factual",
            "expected_target": "elss_lock_in",
            "doc_id": "elss-lock-in",
            "relevant_chunk_ids": [ELSS_MEANING, ELSS_GUIDE],
            "answer_markers": ELSS_MEANING_MARKERS,
        },
        {
            "id": "GD14",
            "question": "What is the process for an account statement?",
            "expected_intent": "factual",
            "expected_target": "statements",
            "doc_id": "capital-gains-statement",
            "relevant_chunk_ids": CAS_DOWNLOAD_CHUNKS,
            "answer_markers": CAS_DOWNLOAD_MARKERS,
            "answer_markers_mode": "any",
            "notes": "Mapped to capital-gains download steps on the AMFI page.",
        },
    ]


# Frozen 10A Path C gold (heading-only era) for before/after comparison.
PATH_C_GOLD_10A: dict[str, list[str]] = {
    "GD01": [
        "elss-lock-in:how-elss-works",
        "elss-lock-in:key-features-of-elss",
    ],
    "GD02": ["elss-lock-in:meaning-of-elss"],
    "GD03": ["elss-lock-in:how-elss-works"],
    "GD04": ["elss-lock-in:benefits-of-elss"],
    "GD05": ["elss-lock-in:key-features-of-elss"],
    "GD06": ["elss-lock-in:a-guide-to-elss-equity-linked-savings-scheme"],
    "GD07": [
        "elss-lock-in:how-elss-works",
        "elss-lock-in:key-features-of-elss",
    ],
    "GD08": [],
    "GD09": [],
    "GD10": ["capital-gains-statement:calculators"],
    "GD11": ["capital-gains-statement:related-articles"],
    "GD12": [],
    "GD13": [
        "elss-lock-in:meaning-of-elss",
        "elss-lock-in:a-guide-to-elss-equity-linked-savings-scheme",
    ],
    "GD14": [],
}
