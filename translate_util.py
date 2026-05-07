 #translate_util.py
try:
    from deep_translator import GoogleTranslator
except Exception:
    GoogleTranslator = None

def translate(text: str, target_lang: str = "hi") -> str:
    if not text:
        return ""
    if GoogleTranslator is None:
        # Fallback: return original if deep_translator not installed
        return text
    try:
        return GoogleTranslator(source="auto", target=target_lang).translate(text)
    except Exception:
        # Fallback on any runtime error
        return text