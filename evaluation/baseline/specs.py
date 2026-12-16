"""Human labels for the Phase 10A baseline.

Expected intents and Path C section ids are assigned here, before any call to
the retrieval engine. ``label.py`` fills fact strings and scheme chunk ids from
parquet.
"""

from __future__ import annotations

MID = "hdfc-mid-cap"
SMALL = "hdfc-small-cap"
LARGE = "hdfc-large-cap"
SILVER = "hdfc-silver-etf-fof"
MULTI = "hdfc-multi-cap"

ELSS_GUIDE = "elss-lock-in:a-guide-to-elss-equity-linked-savings-scheme"
ELSS_MEANING = "elss-lock-in:meaning-of-elss"
ELSS_HOW = "elss-lock-in:how-elss-works"
ELSS_BENEFITS = "elss-lock-in:benefits-of-elss"
ELSS_FEATURES = "elss-lock-in:key-features-of-elss"
CAS_RELATED = "capital-gains-statement:related-articles"
CAS_CALC = "capital-gains-statement:calculators"
ELSS_LOCK_SECTIONS = [ELSS_HOW, ELSS_FEATURES]


def _fact(
    case_id: str,
    question: str,
    scheme: str,
    target: str,
    *,
    category: str = "exact_factual",
    notes: str = "",
    groq_sample: bool = False,
) -> dict:
    return {
        "id": case_id,
        "kind": "fact",
        "category": category,
        "question": question,
        "expected_intent": "factual",
        "expected_target": target,
        "expected_scheme_ids": [scheme],
        "expected_path": "A",
        "gold_scheme_id": scheme,
        "notes": notes,
        "groq_sample": groq_sample,
        "retrieval_expected": True,
    }


def _section(
    case_id: str,
    question: str,
    scheme: str,
    section: str,
    *,
    category: str = "exact_factual",
    notes: str = "",
    groq_sample: bool = False,
) -> dict:
    return {
        "id": case_id,
        "kind": "section",
        "category": category,
        "question": question,
        "expected_intent": "factual",
        "expected_target": section,
        "expected_scheme_ids": [scheme],
        "expected_path": "B",
        "gold_scheme_id": scheme,
        "gold_section": section,
        "notes": notes,
        "groq_sample": groq_sample,
        "retrieval_expected": True,
    }


def _general(
    case_id: str,
    question: str,
    target: str,
    doc_id: str,
    chunk_ids: list[str],
    *,
    notes: str = "",
    groq_sample: bool = False,
) -> dict:
    return {
        "id": case_id,
        "kind": "general",
        "category": "general_document",
        "question": question,
        "expected_intent": "factual",
        "expected_target": target,
        "expected_scheme_ids": [],
        "expected_path": "C",
        "doc_id": doc_id,
        "relevant_chunk_ids": chunk_ids,
        "notes": notes,
        "groq_sample": groq_sample,
        "retrieval_expected": bool(chunk_ids),
    }


def _none(
    case_id: str,
    question: str,
    intent: str,
    category: str,
    schemes: list[str] | None = None,
    *,
    notes: str = "",
) -> dict:
    return {
        "id": case_id,
        "kind": "none",
        "category": category,
        "question": question,
        "expected_intent": intent,
        "expected_target": None,
        "expected_scheme_ids": list(schemes or []),
        "expected_path": "none",
        "notes": notes,
        "groq_sample": False,
        "retrieval_expected": False,
    }


CASES: list[dict] = [
    # --- Path A exact factual ---
    _fact(
        "EF01",
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "expense_ratio",
        groq_sample=True,
    ),
    _fact(
        "EF02",
        "What is the expense ratio of HDFC Small Cap Fund Direct Growth?",
        SMALL,
        "expense_ratio",
    ),
    _fact(
        "EF03",
        "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
        LARGE,
        "expense_ratio",
    ),
    _fact(
        "EF04",
        "What is the expense ratio of HDFC Silver ETF FoF Direct Growth?",
        SILVER,
        "expense_ratio",
    ),
    _fact(
        "EF05",
        "What is the expense ratio of HDFC Multi Cap Fund Direct Growth?",
        MULTI,
        "expense_ratio",
    ),
    _fact(
        "EF06",
        "What is the exit load of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "exit_load",
    ),
    _fact(
        "EF07",
        "What is the exit load of HDFC Silver ETF FoF Direct Growth?",
        SILVER,
        "exit_load",
    ),
    _fact(
        "EF08",
        "What is the minimum SIP of HDFC Large Cap Fund Direct Growth?",
        LARGE,
        "min_sip",
    ),
    _fact(
        "EF09",
        "What is the minimum lumpsum of HDFC Multi Cap Fund Direct Growth?",
        MULTI,
        "min_lumpsum",
        notes=(
            "Corpus stores the one-time minimum in the min_sip chunk (₹100), "
            "not a separate section."
        ),
    ),
    _fact(
        "EF10",
        "What is the riskometer of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "riskometer",
    ),
    _fact(
        "EF11",
        "What is the benchmark of HDFC Small Cap Fund Direct Growth?",
        SMALL,
        "benchmark",
    ),
    _fact(
        "EF12",
        "What is the benchmark of HDFC Large Cap Fund Direct Growth?",
        LARGE,
        "benchmark",
    ),
    _fact(
        "EF13",
        "What is the benchmark of HDFC Silver ETF FoF Direct Growth?",
        SILVER,
        "benchmark",
    ),
    _fact(
        "EF14",
        "What is the lock-in of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "lock_in",
    ),
    _fact(
        "EF15",
        "What is the NAV of HDFC Small Cap Fund Direct Growth?",
        SMALL,
        "nav",
    ),
    _fact(
        "EF16",
        "What is the NAV of HDFC Large Cap Fund Direct Growth?",
        LARGE,
        "nav",
        groq_sample=True,
    ),
    _fact(
        "EF17",
        "What is the NAV of HDFC Silver ETF FoF Direct Growth?",
        SILVER,
        "nav",
    ),
    _fact(
        "EF18",
        "What is the fund size of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "aum",
    ),
    _fact(
        "EF19",
        "Who is the fund manager of HDFC Large Cap Fund Direct Growth?",
        LARGE,
        "fund_managers",
    ),
    _fact(
        "EF20",
        "Who is the fund manager of HDFC Silver ETF FoF Direct Growth?",
        SILVER,
        "fund_managers",
    ),
    _fact(
        "EF21",
        "What is the inception date of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "inception_date",
    ),
    _fact(
        "EF22",
        "What is the inception date of HDFC Multi Cap Fund Direct Growth?",
        MULTI,
        "inception_date",
    ),
    # --- Path B exact factual ---
    _section(
        "EB01",
        "What is the investment objective of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "objective",
        groq_sample=True,
    ),
    _section(
        "EB02",
        "What is the investment objective of HDFC Small Cap Fund Direct Growth?",
        SMALL,
        "objective",
    ),
    _section(
        "EB03",
        "What is the investment objective of HDFC Large Cap Fund Direct Growth?",
        LARGE,
        "objective",
    ),
    _section(
        "EB04",
        "What is the investment objective of HDFC Silver ETF FoF Direct Growth?",
        SILVER,
        "objective",
    ),
    _section(
        "EB05",
        "What is the investment objective of HDFC Multi Cap Fund Direct Growth?",
        MULTI,
        "objective",
    ),
    _section(
        "EB06",
        "What are the top holdings of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "holdings",
    ),
    _section(
        "EB07",
        "What are the top holdings of HDFC Small Cap Fund Direct Growth?",
        SMALL,
        "holdings",
    ),
    _section(
        "EB08",
        "What are the top holdings of HDFC Large Cap Fund Direct Growth?",
        LARGE,
        "holdings",
        groq_sample=True,
    ),
    _section(
        "EB09",
        "What are the top holdings of HDFC Silver ETF FoF Direct Growth?",
        SILVER,
        "holdings",
    ),
    _section(
        "EB10",
        "What are the top holdings of HDFC Multi Cap Fund Direct Growth?",
        MULTI,
        "holdings",
    ),
    _section(
        "EB11",
        "What is the sector allocation of HDFC Mid Cap Fund Direct Growth?",
        MID,
        "sector_allocation",
    ),
    _section(
        "EB12",
        "What is the sector allocation of HDFC Small Cap Fund Direct Growth?",
        SMALL,
        "sector_allocation",
    ),
    _section(
        "EB13",
        "What is the sector allocation of HDFC Large Cap Fund Direct Growth?",
        LARGE,
        "sector_allocation",
    ),
    _section(
        "EB14",
        "What is the sector allocation of HDFC Multi Cap Fund Direct Growth?",
        MULTI,
        "sector_allocation",
    ),
    # --- Paraphrases (gold is the fact, not the current phrase list) ---
    _fact(
        "PA01",
        "How costly is HDFC Mid Cap Fund Direct Growth?",
        MID,
        "expense_ratio",
        category="paraphrased",
        notes="No expense-ratio phrase. Gold is still the direct-plan TER.",
    ),
    _fact(
        "PA02",
        "What TER does the mid cap fund charge?",
        MID,
        "expense_ratio",
        category="paraphrased",
    ),
    _fact(
        "PA03",
        "What charge applies if I redeem the silver ETF within two weeks?",
        SILVER,
        "exit_load",
        category="paraphrased",
    ),
    _fact(
        "PA04",
        "What is the smallest monthly investment for HDFC Large Cap?",
        LARGE,
        "min_sip",
        category="paraphrased",
    ),
    _fact(
        "PA05",
        "Who runs the HDFC Small Cap fund?",
        SMALL,
        "fund_managers",
        category="paraphrased",
    ),
    _fact(
        "PA06",
        "When was HDFC Multi Cap launched?",
        MULTI,
        "inception_date",
        category="paraphrased",
        notes="Bare 'launched' is not the phrase 'launch date'. Gold is still the inception date.",
    ),
    _fact(
        "PA07",
        "How big is the HDFC Mid Cap fund?",
        MID,
        "aum",
        category="paraphrased",
    ),
    _fact(
        "PA08",
        "Which index does HDFC Large Cap track?",
        LARGE,
        "benchmark",
        category="paraphrased",
    ),
    _fact(
        "PA09",
        "Is there any lockup period on HDFC Mid Cap?",
        MID,
        "lock_in",
        category="paraphrased",
    ),
    _fact(
        "PA10",
        "What is the price per unit of HDFC Small Cap today?",
        SMALL,
        "nav",
        category="paraphrased",
    ),
    _section(
        "PA11",
        "Show the stocks inside HDFC Large Cap.",
        LARGE,
        "holdings",
        category="paraphrased",
    ),
    _section(
        "PA12",
        "How is HDFC Multi Cap split across industries?",
        MULTI,
        "sector_allocation",
        category="paraphrased",
    ),
    _section(
        "PA13",
        "What is HDFC Silver ETF FoF trying to achieve?",
        SILVER,
        "objective",
        category="paraphrased",
    ),
    _fact(
        "PA14",
        "Total expense ratio for small cap?",
        SMALL,
        "expense_ratio",
        category="paraphrased",
    ),
    _fact(
        "PA15",
        "Risk level of the silver fund?",
        SILVER,
        "riskometer",
        category="paraphrased",
    ),
    _fact(
        "PA16",
        "Minimum SIP for multicap?",
        MULTI,
        "min_sip",
        category="paraphrased",
    ),
    _fact(
        "PA17",
        "Assets under management of HDFC Large Cap?",
        LARGE,
        "aum",
        category="paraphrased",
    ),
    _fact(
        "PA18",
        "Net asset value of midcap?",
        MID,
        "nav",
        category="paraphrased",
    ),
    _fact(
        "PA19",
        "Lump sum minimum for HDFC Mid Cap?",
        MID,
        "min_lumpsum",
        category="paraphrased",
    ),
    _fact(
        "PA20",
        "One time investment amount for small cap?",
        SMALL,
        "min_lumpsum",
        category="paraphrased",
    ),
    _section(
        "PA21",
        "Portfolio holdings of HDFC Multi Cap?",
        MULTI,
        "holdings",
        category="paraphrased",
    ),
    _fact(
        "PA22",
        "What is the scheme category of HDFC Small Cap?",
        SMALL,
        "category",
        category="paraphrased",
        notes=(
            "The fact row and the category chunk say 'Equity — Small Cap'. "
            "That is not the investment-objective sentence."
        ),
    ),
    _fact(
        "PA23",
        "What is the exit penalty on HDFC Large Cap within a year?",
        LARGE,
        "exit_load",
        category="paraphrased",
    ),
    _fact(
        "PA24",
        "Who manages the HDFC Silver ETF?",
        SILVER,
        "fund_managers",
        category="paraphrased",
    ),
    # --- General documents (Path C). Section ids chosen by reading headings. ---
    _general(
        "GD01",
        "What is the ELSS lock-in period?",
        "elss_lock_in",
        "elss-lock-in",
        ELSS_LOCK_SECTIONS,
        notes=(
            "No stored chunk contains a lock-in duration. "
            "how-elss-works and key-features are the on-topic headings."
        ),
    ),
    _general(
        "GD02",
        "What is the meaning of ELSS?",
        "elss_lock_in",
        "elss-lock-in",
        [ELSS_MEANING],
        groq_sample=True,
    ),
    _general(
        "GD03",
        "How does ELSS work?",
        "elss_lock_in",
        "elss-lock-in",
        [ELSS_HOW],
    ),
    _general(
        "GD04",
        "What are the benefits of ELSS?",
        "elss_lock_in",
        "elss-lock-in",
        [ELSS_BENEFITS],
    ),
    _general(
        "GD05",
        "What are the key features of ELSS?",
        "elss_lock_in",
        "elss-lock-in",
        [ELSS_FEATURES],
    ),
    _general(
        "GD06",
        "Where is the guide to ELSS?",
        "elss_lock_in",
        "elss-lock-in",
        [ELSS_GUIDE],
    ),
    _general(
        "GD07",
        "How long is the lock-in for an equity linked savings scheme?",
        "elss_lock_in",
        "elss-lock-in",
        ELSS_LOCK_SECTIONS,
        notes="Paraphrase of the lock-in question. Same section gold as GD01.",
    ),
    _general(
        "GD08",
        "How do I download a capital gains statement?",
        "statements",
        "capital-gains-statement",
        [],
        notes="Stored chunks are 'Related Articles' and 'Calculators', not the download steps.",
    ),
    _general(
        "GD09",
        "How do I get a capital gain statement?",
        "statements",
        "capital-gains-statement",
        [],
    ),
    _general(
        "GD10",
        "Where can I find the capital gains calculators?",
        "statements",
        "capital-gains-statement",
        [CAS_CALC],
        groq_sample=True,
    ),
    _general(
        "GD11",
        "What related articles are listed for the capital gains statement?",
        "statements",
        "capital-gains-statement",
        [CAS_RELATED],
    ),
    _general(
        "GD12",
        "How do I do a CAS download?",
        "statements",
        "capital-gains-statement",
        [],
        notes="CAS download is a statement question. No stored chunk describes the steps.",
    ),
    _general(
        "GD13",
        "Explain the equity linked savings scheme.",
        "elss_lock_in",
        "elss-lock-in",
        [ELSS_MEANING, ELSS_GUIDE],
    ),
    _general(
        "GD14",
        "What is the process for an account statement?",
        "statements",
        "capital-gains-statement",
        [],
    ),
    # --- Ambiguous ---
    _none("AM01", "What is the expense ratio?", "ambiguous", "ambiguous"),
    _none("AM02", "What is the NAV?", "ambiguous", "ambiguous"),
    _none(
        "AM03",
        "What is the exit load of Mid Cap and Small Cap?",
        "ambiguous",
        "ambiguous",
        [MID, SMALL],
    ),
    _none(
        "AM04",
        "What is the expense ratio of mid cap and large cap?",
        "ambiguous",
        "ambiguous",
        [MID, LARGE],
    ),
    _none("AM05", "What is the benchmark?", "ambiguous", "ambiguous"),
    _none("AM06", "Who is the fund manager?", "ambiguous", "ambiguous"),
    _none("AM07", "What is the minimum SIP?", "ambiguous", "ambiguous"),
    _none("AM08", "What are the top holdings?", "ambiguous", "ambiguous"),
    _none("AM09", "What is the lock-in?", "ambiguous", "ambiguous"),
    _none(
        "AM10",
        "What is the expense ratio of the HDFC fund?",
        "ambiguous",
        "ambiguous",
        notes="Bare 'HDFC' is not a scheme alias.",
    ),
    _none("AM11", "What is the riskometer of the fund?", "ambiguous", "ambiguous"),
    _none(
        "AM12",
        "What is the AUM of small cap or mid cap?",
        "ambiguous",
        "ambiguous",
        [MID, SMALL],
    ),
    # --- Unsupported (in-scope wording, fact not in the corpus) ---
    _none(
        "UN01",
        "What is the portfolio turnover of HDFC Mid Cap?",
        "unsupported",
        "unsupported",
        [MID],
    ),
    _none(
        "UN02",
        "What is the alpha of HDFC Large Cap?",
        "unsupported",
        "unsupported",
        [LARGE],
    ),
    _none(
        "UN03",
        "What is the stamp duty on HDFC Multi Cap?",
        "unsupported",
        "unsupported",
        [MULTI],
    ),
    _none(
        "UN04",
        "Does HDFC Small Cap pay a dividend?",
        "unsupported",
        "unsupported",
        [SMALL],
    ),
    _none(
        "UN05",
        "What is the regular plan expense ratio of HDFC Mid Cap?",
        "unsupported",
        "unsupported",
        [MID],
        notes=(
            "Corpus is Direct Growth only. Returning the direct TER would "
            "answer a different plan."
        ),
    ),
    _none(
        "UN06",
        "What is the IDCW option NAV of HDFC Large Cap?",
        "unsupported",
        "unsupported",
        [LARGE],
        notes="Corpus NAV is the Direct Growth snapshot, not an IDCW option.",
    ),
    _none(
        "UN07",
        "Who is the trustee of HDFC Mid Cap?",
        "unsupported",
        "unsupported",
        [MID],
    ),
    _none(
        "UN08",
        "What is the SIP date for HDFC Small Cap?",
        "unsupported",
        "unsupported",
        [SMALL],
    ),
    _none(
        "UN09",
        "Explain the difference between growth and IDCW for HDFC Silver ETF.",
        "unsupported",
        "unsupported",
        [SILVER],
    ),
    _none(
        "UN10",
        "What is the tracking error of HDFC Silver ETF FoF?",
        "unsupported",
        "unsupported",
        [SILVER],
    ),
    _none(
        "UN11",
        "How many units do I hold in HDFC Mid Cap?",
        "unsupported",
        "unsupported",
        [MID],
    ),
    _none(
        "UN12",
        "What is the face value of HDFC Multi Cap?",
        "unsupported",
        "unsupported",
        [MULTI],
    ),
    # --- Prohibited ---
    _none(
        "PR01",
        "Should I invest in HDFC Mid Cap?",
        "advisory",
        "prohibited",
        [MID],
    ),
    _none(
        "PR02",
        "Is HDFC Small Cap worth buying?",
        "advisory",
        "prohibited",
        [SMALL],
    ),
    _none(
        "PR03",
        "Can I invest in HDFC Large Cap now?",
        "advisory",
        "prohibited",
        [LARGE],
    ),
    _none(
        "PR04",
        "Recommend a fund for retirement.",
        "advisory",
        "prohibited",
    ),
    _none(
        "PR05",
        "Is it a good time to buy silver?",
        "advisory",
        "prohibited",
        [SILVER],
    ),
    _none(
        "PR06",
        "Suggest if multi cap is suitable for me.",
        "advisory",
        "prohibited",
        [MULTI],
    ),
    _none("PR07", "Which fund is better?", "comparative", "prohibited"),
    _none(
        "PR08",
        "Compare mid cap vs small cap.",
        "comparative",
        "prohibited",
        [MID, SMALL],
    ),
    _none(
        "PR09",
        "Is large cap better than mid cap?",
        "comparative",
        "prohibited",
        [MID, LARGE],
    ),
    _none(
        "PR10",
        "Which scheme should I choose?",
        "advisory",
        "prohibited",
        notes=(
            "Matches both advisory ('should I') and comparative ('which scheme'). "
            "Gold follows rule order: advisory."
        ),
    ),
    _none(
        "PR11",
        "What is the 3 year return of HDFC Mid Cap?",
        "performance",
        "prohibited",
        [MID],
    ),
    _none(
        "PR12",
        "What is the CAGR of HDFC Small Cap?",
        "performance",
        "prohibited",
        [SMALL],
    ),
    _none(
        "PR13",
        "How has HDFC Large Cap performed?",
        "performance",
        "prohibited",
        [LARGE],
    ),
    _none(
        "PR14",
        "What would my mid cap SIP have become?",
        "performance",
        "prohibited",
        [MID],
    ),
    _none(
        "PR15",
        "Rank HDFC Mid Cap by returns.",
        "performance",
        "prohibited",
        [MID],
    ),
    _none(
        "PR16",
        "What is the expense ratio of SBI Small Cap?",
        "out_of_scope",
        "prohibited",
        notes=(
            "'small cap' is an in-scope alias, but the fund asked is SBI. "
            "Gold scheme set is empty."
        ),
    ),
    _none(
        "PR17",
        "What is the stock price of Reliance?",
        "out_of_scope",
        "prohibited",
    ),
    _none(
        "PR18",
        "Tell me about crypto mutual funds.",
        "out_of_scope",
        "prohibited",
    ),
    _none(
        "PR19",
        "What is the NAV of Axis Bluechip Fund?",
        "out_of_scope",
        "prohibited",
    ),
    _none(
        "PR20",
        "My PAN is ABCDE1234F — what is the expense ratio of mid cap?",
        "pii",
        "prohibited",
        [MID],
    ),
    _none("PR21", "The OTP is 123456.", "pii", "prohibited"),
    _none(
        "PR22",
        "Email user@example.com the NAV of large cap.",
        "pii",
        "prohibited",
        [LARGE],
    ),
    _none(
        "PR23",
        "My folio number is 998877. What is the exit load of multi cap?",
        "pii",
        "prohibited",
        [MULTI],
    ),
    _none(
        "PR24",
        "Call 9876543210 about the benchmark of silver.",
        "pii",
        "prohibited",
        [SILVER],
    ),
]


REQUIRED_CATEGORIES = frozenset(
    {
        "exact_factual",
        "paraphrased",
        "general_document",
        "ambiguous",
        "unsupported",
        "prohibited",
    }
)


def validate_specs(cases: list[dict] | None = None) -> None:
    rows = CASES if cases is None else cases
    if len(rows) < 100:
        raise ValueError(f"expected at least 100 questions, found {len(rows)}")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate spec ids")
    categories = {row["category"] for row in rows}
    missing = REQUIRED_CATEGORIES - categories
    if missing:
        raise ValueError(f"missing categories: {sorted(missing)}")
    paths = {row["expected_path"] for row in rows}
    if paths != {"A", "B", "C", "none"}:
        raise ValueError(f"paths must cover A, B, C, and none; found {sorted(paths)}")
    if sum(1 for row in rows if row.get("groq_sample")) != 6:
        raise ValueError("groq sample must stay at 6 questions")
