import re
from collections import Counter
from datetime import datetime
import numpy as np

NOW = datetime.now()

# ---------------- cleaning ----------------
BOILER_MARKERS = ["equal employment opportunity", "equal opportunity employer",
                  "why work with us", "awards and accolades", "regards,", "thanks and regards"]
_EMAIL = re.compile(r"\S+@\S+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_PHONE = re.compile(r"\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4}")

def _strip_contacts(t):
    t = _EMAIL.sub(" ", t); t = _URL.sub(" ", t); return _PHONE.sub(" ", t)

def clean_jd(text):
    t = text or ""
    low = t.lower()
    cuts = [c for c in (low.find(m) for m in BOILER_MARKERS) if c > 200]
    if cuts:
        t = t[:min(cuts)]
    return re.sub(r"\s+", " ", _strip_contacts(t)).strip()

def clean_resume(text):
    return _strip_contacts(text or "")   # keep newlines (section detection)

# ---------------- skills ----------------
def tokenize(s):
    toks = re.findall(r"[a-z0-9][a-z0-9\+#\.]*", s.lower())
    return [t.strip(".") for t in toks if t.strip(".")]

def ngrams(tokens, n=3):
    out = set()
    for i in range(len(tokens)):
        for k in range(1, n + 1):
            if i + k <= len(tokens):
                out.add(" ".join(tokens[i:i + k]))
    return out

STOP = {"the", "and", "million", "basis", "solutions", "entrees", "assembly", "other", "etc",
        "all", "sales and", "the accounting", "the accounts", "ability", "skills", "work"}

def skills_section(resume):
    i = resume.rfind("\nSkills")
    return resume[i + 7:] if i >= 0 else ""

def build_vocab(resumes, min_docs=5):
    cnt = Counter()
    for r in set(resumes):
        items = {" ".join(tokenize(x)) for x in re.split(r"[,;•|]", skills_section(r))}
        for it in items:
            if it and 2 <= len(it) <= 30 and len(it.split()) <= 3 and it not in STOP:
                cnt[it] += 1
    return {k for k, v in cnt.items() if v >= min_docs}

def skills_in(text, vocab):
    return vocab & ngrams(tokenize(text))

# ---------------- experience ----------------
def experience_years(text):
    iv = []
    pat = r"\b(\d{1,2})/((?:19|20)\d{2})\s*[-–]+\s*(?:(\d{1,2})/((?:19|20)\d{2})|(present|current|now|till date))"
    for m in re.finditer(pat, text, re.I):
        sm, sy = int(m.group(1)), int(m.group(2))
        if not 1 <= sm <= 12:
            continue
        if m.group(5):
            em, ey = NOW.month, NOW.year
        else:
            em, ey = int(m.group(3)), int(m.group(4))
            if not 1 <= em <= 12:
                continue
        s, e = sy * 12 + sm, ey * 12 + em
        if e >= s:
            iv.append((s, e))
    if not iv:  # fallback: year-only ranges (may include education years: documented limitation)
        for m in re.finditer(r"\b((?:19|20)\d{2})\s*(?:-|–|to)\s*((?:19|20)\d{2}|present|current|now)", text, re.I):
            sy = int(m.group(1)); ey = int(m.group(2)) if m.group(2).isdigit() else NOW.year
            if ey >= sy:
                iv.append((sy * 12, ey * 12))
    yrs = None
    if iv:
        iv.sort(); total = 0; cs, ce = iv[0]
        for s, e in iv[1:]:
            if s <= ce: ce = max(ce, e)
            else: total += ce - cs; cs, ce = s, e
        total += ce - cs
        yrs = total / 12
    stated = [int(x) for x in re.findall(
        r"(\d{1,2})\+?\s*(?:years|yrs)\s+(?:of\s+)?(?:[\w\-]+\s+){0,3}?experience", text, re.I)]
    cands = [v for v in (yrs, max(stated) if stated else None) if v is not None]
    return float(min(max(cands), 45)) if cands else np.nan

def required_years(jd):
    v = [int(x) for x in re.findall(r"(\d{1,2})\s*\+?\s*(?:-\s*\d{1,2}\s*)?(?:years|yrs)", jd, re.I)]
    v = [x for x in v if 0 < x <= 30]
    return float(max(v)) if v else np.nan

# ---------------- education ----------------
def _pat(words):
    return re.compile(r"(?<![A-Za-z])(?:%s)(?![A-Za-z])" % "|".join(words), re.I)

_EDU = [
    (4, _pat([r"ph\.?\s?d", "doctorate", "doctoral"])),
    (3, _pat(["master of", r"master'?s", "masters", "mba", r"m\.?tech", "msc", r"m\.s\."])),
    (2, _pat(["bachelor", "bachelors", r"bachelor'?s", r"b\.?tech", "bsc", r"b\.s\.", "bs"])),
    (1, _pat([r"associate'?s degree", "associates degree", "associate degree", "associate of", "diploma"])),
]

def _levels(text):
    return [lvl for lvl, p in _EDU if p.search(text)]

def education_level(text):
    l = _levels(text); return float(max(l)) if l else np.nan

def required_education(jd):
    l = _levels(jd); return float(min(l)) if l else np.nan   # "Bachelor's or Master's" -> 2

# ---------------- profiles and pair features ----------------
def profile_resume(text, vocab):
    t = clean_resume(text)
    return {"skills": skills_in(t, vocab), "years": experience_years(t),
            "edu": education_level(t), "n_words": len(t.split())}

def profile_jd(text, vocab):
    t = clean_jd(text)
    return {"skills": skills_in(t, vocab), "req_years": required_years(t),
            "req_edu": required_education(t), "n_words": len(t.split()), "clean": t}

def _gap(a, b):
    return np.nan if (np.isnan(a) or np.isnan(b)) else a - b

def combine(rp, jp):
    rs, js = rp["skills"], jp["skills"]
    m = rs & js
    return {
        "n_jd_skills": len(js), "n_res_skills": len(rs), "n_matched": len(m),
        "skill_coverage": len(m) / len(js) if js else np.nan,
        "skill_jaccard": len(m) / len(rs | js) if (rs | js) else np.nan,
        "res_years": rp["years"], "jd_years": jp["req_years"],
        "exp_gap": _gap(rp["years"], jp["req_years"]),
        "res_edu": rp["edu"], "jd_edu": jp["req_edu"],
        "edu_gap": _gap(rp["edu"], jp["req_edu"]),
        "jd_skills_missing": int(not js),
        "res_years_missing": int(np.isnan(rp["years"])),
        "jd_years_missing": int(np.isnan(jp["req_years"])),
        "res_edu_missing": int(np.isnan(rp["edu"])),
        "jd_edu_missing": int(np.isnan(jp["req_edu"])),
    }
