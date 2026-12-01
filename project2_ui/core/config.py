"""Display labels follow the AI core class identifiers; order matches v6."""

CLASSES = ("Health", "Other", "Rust")
CLASS_LABELS = {"Health": "Khỏe mạnh", "Rust": "Gỉ sắt", "Other": "Khác"}
CLASS_COLORS = {"Health": "#8ec9a7", "Rust": "#d9a270", "Other": "#a5b6b0"}
UI_FONT = '"Be Vietnam Pro", "Segoe UI", Arial, sans-serif'
HEADING_FONT = '"Fraunces", Georgia, serif'
# Labels for stored/exported results, including historical RGB records.
# The analysis screen currently accepts multimodal input only.
MODES = {"rgb": "RGB", "multimodal": "RGB + MS + HS"}
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_RGB_BYTES = 10 * 1024 * 1024
MAX_ARRAY_BYTES = 128 * 1024 * 1024
MAX_RGB_PIXELS = 24_000_000
HISTORY_LIMIT = 100
SAMPLE_LABELS = {
    "health": "Lá khỏe mạnh",
    "rust": "Lá có dấu hiệu gỉ sắt",
    "other": "Tình trạng khác",
}
THEME = {
    "base": "dark",
    "primaryColor": "#cfad73",
    "backgroundColor": "#0b1512",
    "secondaryBackgroundColor": "#14241e",
    "textColor": "#f2eee4",
    "font": UI_FONT,
}
