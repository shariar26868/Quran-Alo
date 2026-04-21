import json
import os
import re
import logging

logger = logging.getLogger(__name__)

# -------------------------------------------------------
# Arabic diacritics (harakat) removal
# Whisper often skips these, so we strip them before matching
# -------------------------------------------------------
ARABIC_DIACRITICS = re.compile(
    "[\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0653\u0654\u0655\u0670]"
)

def remove_diacritics(text: str) -> str:
    """Remove Arabic harakat/diacritics from text."""
    return ARABIC_DIACRITICS.sub("", text).strip()


def load_index(data_dir: str) -> list[dict]:
    """
    Load all surah JSON files from data_dir into a flat in-memory list.
    Each element represents one ayah with all its metadata.

    Expected JSON structure per file:
    {
        "surah": "الفاتحة",
        "number": 1,
        "ayahs": [
            {
                "ayah_number": 1,
                "text": "...",
                "tafsir": [{"type": "...", "text": "..."}]
            },
            ...
        ]
    }
    """
    index = []
    loaded_surahs = 0
    loaded_ayahs = 0

    if not os.path.isdir(data_dir):
        logger.error(f"Data directory not found: {data_dir}")
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Load files in numeric order — handles any naming format:
    # e.g. 1.json, 001_al-fatiha.json, al-fatiha.json, etc.
    # Extracts the leading number prefix for sorting; falls back to alphabetical.
    def sort_key(filename: str) -> int:
        # Take all leading digits from the filename
        match = re.match(r"^(\d+)", filename)
        return int(match.group(1)) if match else 9999

    json_files = sorted(
        [f for f in os.listdir(data_dir) if f.endswith(".json")],
        key=sort_key,
    )

    if not json_files:
        logger.warning(f"No JSON files found in {data_dir}")
        return index

    for filename in json_files:
        filepath = os.path.join(data_dir, filename)
        
        # Extract english name from filename, e.g. "001_al-fatiha.json" -> "Al Fatiha" -> "Al-Fatiha"
        # We replace spaces with hyphens to look better, but title case it first.
        name_match = re.search(r"^\d+_(.*?)\.json", filename)
        if name_match:
            raw_en = name_match.group(1)
            # Remove hyphens/underscores to title case, then put a hyphen back usually or just use space
            surah_name_en = raw_en.replace("-", " ").title()
        else:
            surah_name_en = "Unknown"

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                surah_data = json.load(f)

            surah_name = surah_data.get("surah", "")
            surah_number = surah_data.get("number", 0)
            ayahs = surah_data.get("ayahs", [])

            for ayah in ayahs:
                raw_text = ayah.get("text", "")
                clean_text = remove_diacritics(raw_text)

                index.append({
                    "surah_number": surah_number,
                    "surah_name": surah_name,
                    "surah_name_en": surah_name_en,
                    "ayah_number": ayah.get("ayah_number", 0),
                    "text": raw_text,           # original with diacritics
                    "text_clean": clean_text,   # stripped for matching
                    "tafsir": ayah.get("tafsir", []),
                    "surah_full": surah_data,   # full surah object if needed
                })
                loaded_ayahs += 1

            loaded_surahs += 1

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Skipping {filename}: {e}")

    logger.info(f"Index built: {loaded_surahs} surahs, {loaded_ayahs} ayahs loaded into memory.")
    return index
