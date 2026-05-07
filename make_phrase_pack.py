# make_phrase_pack.py
import json, itertools, random, os

# Optional: use WordNet to expand synonyms (install nltk and wordnet data)
USE_WORDNET = True
try:
    if USE_WORDNET:
        import nltk
        from nltk.corpus import wordnet as wn
        # make sure data exists; if not the user can run: nltk.download('wordnet')
except Exception:
    USE_WORDNET = False

# 1) Base wordlists (extend as you like)
core_objects = ["water","food","medicine","phone","charger","book","notes","help","cab","auto","bus","train","home","school","college","market","store","door","window"]
adjectives = ["hungry","thirsty","tired","sick","cold","hot","busy","late","lost"]
people = ["friend","family","teacher","boy","girl","man","woman","child"]
verbs = ["need","want","want_to","call","open","close","bring","send","go","come","find"]
greetings = ["hello","hi","thanks","thank","sorry"]

# 2) Template set (pattern tokens are lowercase)
# pattern: list of tokens to match (these become phrase keys)
# sentence_template: format string using `{X}`, `{OBJ}`, `{P}`, etc.
TEMPLATES = [
    (["{OBJ}"], "I need {OBJ}."),
    (["need","{OBJ}"], "I need {OBJ}, please."),
    (["want","{OBJ}"], "I want {OBJ}."),
    (["very","{ADJ}"], "I am very {ADJ}."),
    (["i","am","{ADJ}"], "I am {ADJ}."),
    (["call","{P}"], "Please call my {P}."),
    (["{OBJ}","bad"], "That {OBJ} is being rude."),  # careful: maybe not for objects; keep for people
    (["open","{OBJ}"], "Please open the {OBJ}."),
    (["close","{OBJ}"], "Please close the {OBJ}."),
    (["go","{OBJ}"], "I am going to the {OBJ}."),
    (["help"], "Please help me."),
    (["{OBJ}","low"], "My {OBJ} is low."),
    (["how","are","you"], "How are you?"),
]

# 3) Expand slots to values
slot_values = {
    "{OBJ}": core_objects,
    "{ADJ}": adjectives,
    "{P}": people,
}

# 4) Optional WordNet expansion (adds synonyms for OBJ/ADJ to increase coverage)
def wordnet_expansions(words):
    ex = set(words)
    if not USE_WORDNET: 
        return list(ex)
    for w in list(words):
        try:
            for syn in wn.synsets(w):
                for lemma in syn.lemmas():
                    token = lemma.name().replace("_", " ").lower()
                    # filter out multiword synonyms and very short tokens
                    if " " not in token and len(token) > 2:
                        ex.add(token)
        except Exception:
            pass
    return sorted(ex)

# apply optional expansion (you can toggle USE_WORDNET)
if USE_WORDNET:
    for k in ("{OBJ}","{ADJ}"):
        slot_values[k] = wordnet_expansions(slot_values[k])

# 5) Build rules
rules = []
for pat, sent_tmpl in TEMPLATES:
    # find slots in pattern
    slots_in_pat = [tok for tok in pat if tok.startswith("{") and tok.endswith("}")]
    if slots_in_pat:
        # create cartesian product of each slot's values
        lists = [slot_values[s] for s in slots_in_pat]
        for combo in itertools.product(*lists):
            p = []
            sent = sent_tmpl
            combo_map = dict(zip(slots_in_pat, combo))
            for tok in pat:
                if tok in combo_map:
                    p.append(combo_map[tok].lower())
                    # replace token in sentence template with proper form
                    sent = sent.replace(tok, combo_map[tok])
                else:
                    p.append(tok)
            rules.append(( [t.lower() for t in p], sent))
    else:
        rules.append(( [t.lower() for t in pat], sent_tmpl))

# 6) Add single-word special cases (greetings etc.)
for g in greetings:
    rules.append(([g], "Hello!" if g in ("hello","hi") else "Thank you."))

# 7) Deduplicate and filter obviously bad patterns
seen = set()
final_rules = []
for pat, sent in rules:
    key = (" ".join(pat).strip(), sent.strip())
    if key in seen: 
        continue
    seen.add(key)
    # filter: avoid nonsensical mappings like "water bad" -> rude sentence about object
    if "bad" in pat and any(w in people for w in pat):
        final_rules.append((pat, sent))
        continue
    if "bad" in pat and not any(w in people for w in pat):
        # skip object-bad combos unless explicitly desired
        continue
    final_rules.append((pat, sent))

random.shuffle(final_rules)

# 8) Build COMMON_WORDS from all tokens used
common_words = set()
for pat, _ in final_rules:
    for t in pat:
        if t.isalpha():
            common_words.add(t.lower())

# Save to JSON files
os.makedirs("generated_pack", exist_ok=True)
with open("generated_pack/phrase_rules.json", "w", encoding="utf-8") as f:
    json.dump([{"pattern": p, "sentence": s} for p, s in final_rules], f, ensure_ascii=False, indent=2)

with open("generated_pack/common_words.json", "w", encoding="utf-8") as f:
    json.dump(sorted(common_words), f, ensure_ascii=False, indent=2)

print("Wrote generated_pack/phrase_rules.json and common_words.json")
print("Rules:", len(final_rules), "Common words:", len(common_words))