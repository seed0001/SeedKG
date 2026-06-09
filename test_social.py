import sys
sys.path.insert(0, '.')
from src.social_model import SocialDetector, SocialType

d = SocialDetector()

tests = [
    ("boy I'm hurting today I really don't feel good", "distress, not intro"),
    ("no that's not my name that's how I'm feeling right now", "distress, not intro"),
    ("why won't you listen to what I'm saying", "frustration"),
    ("my name is Travis", "valid intro"),
    ("I'm Travis", "valid intro (proper name)"),
    ("I'm fine thanks", "wellbeing response"),
]

for text, label in tests:
    r = d.detect(text)
    types_str = [t.value for t in r.types]
    print(f"[{label}]")
    print(f"  Input:         {text!r}")
    print(f"  is_social:     {r.is_social}")
    print(f"  types:         {types_str}")
    print(f"  extracted_name:{r.extracted_name!r}")
    print()
