"""Usage: python set_author.py "Your Full Name"  - replaces the YOUR NAME placeholder everywhere in the repo."""
import sys, pathlib
if len(sys.argv) < 2: sys.exit('Usage: python set_author.py "Your Full Name"')
name = sys.argv[1]; n = 0
for p in pathlib.Path(__file__).parent.rglob("*"):
    if p.suffix in {".md", ".py", ".ipynb", ".html", ".json"} and p.name != "set_author.py":
        t = p.read_text(encoding="utf-8")
        if "YOUR NAME" in t: p.write_text(t.replace("YOUR NAME", name), encoding="utf-8"); n += 1
print(f"Updated {n} files with author name: {name}")
