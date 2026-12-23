import sys, glob, re, collections, json
sys.path.insert(0, ".")
from bs4 import BeautifulSoup
from price_agent import extract as X
NOLLM = type("L", (), {"enabled": False})()
tot = collections.defaultdict(lambda: collections.Counter())
for f in sorted(glob.glob(".cache/*.html")):
    html = open(f, encoding="utf-8").read()
    soup = BeautifulSoup(html, "html.parser")
    can = soup.find("link", rel="canonical")
    url = (can.get("href") if can else "") or ""
    dom = re.sub(r"^https?://(www\.)?", "", url).split("/")[0]
    is_product = ("/pd/" in url) or ("/product/" in url) or re.search(r"/p/\d+$", url)
    if not is_product:
        continue
    truth = None
    if dom == "emag.bg":
        m = re.search(r'data-test="main-price">([\d.\s]+)<sup>(?:<small[^>]*>[^<]*</small>)?(\d+)</sup>', html)
        truth = float(m.group(1).replace(".", "").replace(" ", "") + "." + m.group(2)) if m else None
    else:
        j = X.from_jsonld(BeautifulSoup(html, "html.parser"), url, dom)
        truth = j.price if j else None
    chosen = X.extract_offer(html, url, dom, NOLLM)
    css = X.from_price_class(BeautifulSoup(html, "html.parser"), url, dom)
    ok = chosen is not None and truth is not None and abs(chosen.price - truth) < 0.011
    t = tot[dom]; t["pages"] += 1; t["ok"] += ok; t["src_" + (chosen.source if chosen else "none")] += 1
    t["css_ok"] += bool(css and truth and abs(css.price - truth) < 0.011)
    if not ok or "-v" in sys.argv:
        print(dom, "| truth", truth, "| chosen", chosen and (chosen.source, chosen.price), "| css", css and css.price, "|", X._title(soup)[:50])
for d, t in tot.items():
    print(d, dict(t))
