import logging
from rapidfuzz import process, fuzz
from indexer import remove_diacritics

logger = logging.getLogger(__name__)

# Minimum similarity score to accept a match (0-100)
SCORE_CUTOFF = 55


def find_ayah(query_text: str, index: list[dict]) -> dict | None:
    """
    Find the best matching ayah from the in-memory index.

    Strategy:
    - Strip diacritics from query (Whisper often omits them)
    - Use partial_ratio so partial recitations still match
    - Return None if no match exceeds SCORE_CUTOFF

    Args:
        query_text: Arabic text from Whisper transcription
        index: flat list of all ayahs built by indexer.py

    Returns:
        dict with matched ayah + confidence score, or None
    """
    if not query_text or not index:
        return None

    query_clean = remove_diacritics(query_text)
    logger.debug(f"Matching query: '{query_clean}'")

    # Extract all clean ayah texts for matching
    candidates = [item["text_clean"] for item in index]

    # We use partial_ratio (good for short queries) and ratio (good for full match)
    # WRatio is avoided because it gives disproportionately high scores to wildly different-length strings
    result_partial = process.extractOne(
        query_clean,
        candidates,
        scorer=fuzz.partial_ratio,
        score_cutoff=SCORE_CUTOFF,
    )

    result_ratio = process.extractOne(
        query_clean,
        candidates,
        scorer=fuzz.ratio,
        score_cutoff=SCORE_CUTOFF,
    )

    # Pick the result with the higher confidence
    best_result = None
    if result_partial and result_ratio:
        best_result = result_partial if result_partial[1] >= result_ratio[1] else result_ratio
    elif result_partial:
        best_result = result_partial
    elif result_ratio:
        best_result = result_ratio

    if not best_result:
        logger.info(f"No match found for query: '{query_clean}'")
        return None

    matched_text, score, matched_index = best_result
    matched_ayah = index[matched_index]

    logger.info(
        f"Match found: Surah {matched_ayah['surah_number']} ({matched_ayah['surah_name_en']}) "
        f"Ayah {matched_ayah['ayah_number']} — score: {score:.1f}"
    )

    return {
        "confidence": round(score, 1),
        "surah_number": matched_ayah["surah_number"],
        "surah_name": matched_ayah["surah_name"],
        "surah_name_en": matched_ayah.get("surah_name_en", ""),
        "ayah_number": matched_ayah["ayah_number"],
        "ayah_text": matched_ayah["text"],
        "tafsir": matched_ayah["tafsir"],
    }
