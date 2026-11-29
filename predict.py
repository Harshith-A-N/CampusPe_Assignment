import re
import numpy as np, pandas as pd, joblib
from features import clean_resume, profile_resume, profile_jd, combine, skills_in

_ART = None
def _load(path="final_model.joblib"):
    global _ART
    if _ART is None:
        _ART = joblib.load(path)
    return _ART

_PREF = re.compile(r"\b(preferred|nice to have|nice-to-have|a plus|desirable|bonus|good to have|optional|advantage)\b", re.I)
EDU_NAME = {1: "Associate/Diploma", 2: "Bachelor's", 3: "Master's", 4: "PhD"}
DENY = {"inc","type","cases","functional","approach","art","ad","al","az","ant","access","agency","academic","administrative","million","basis","other","work","skills","ability"}
LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]
SCORE_MEANING = ("0-100 = expected suitability from model class probabilities: "
                 "100*(0.5*P(partial) + P(suitable)). ~0 = almost surely unsuitable, ~50 = partial, ~100 = almost surely suitable. "
                 "It is NOT a percentage of requirements met.")

def _f(x, nd=2):
    return None if (x is None or (isinstance(x, float) and np.isnan(x))) else round(float(x), nd)

def _split_requirements(jd_clean, vocab):
    """Skills in sentences flagged 'preferred / nice to have' are optional; everything else is treated as required."""
    sents = re.split(r"(?<=[.;!?])\s+|\s[•\-–]\s", jd_clean)
    mand, opt = set(), set()
    for s in sents:
        found = skills_in(s, vocab)
        (opt if _PREF.search(s) else mand).update(found)
    return mand, opt - mand

def _exp_assess(ry, jy):
    if np.isnan(jy):
        return {"status": "not_specified_in_jd", "resume_years": _f(ry), "required_years": None,
                "detail": "JD does not state required years of experience."}
    if np.isnan(ry):
        return {"status": "unknown_missing_info", "resume_years": None, "required_years": _f(jy, 0),
                "detail": f"JD asks for about {jy:.0f}+ years; years could not be determined from the resume. "
                          "This is missing information, not a confirmed mismatch."}
    if ry >= jy:
        return {"status": "meets", "resume_years": _f(ry, 1), "required_years": _f(jy, 0),
                "detail": f"Resume shows about {ry:.1f} years vs {jy:.0f}+ required."}
    return {"status": "confirmed_shortfall", "resume_years": _f(ry, 1), "required_years": _f(jy, 0),
            "detail": f"Resume shows about {ry:.1f} years vs {jy:.0f}+ required (shortfall {jy - ry:.1f})."}

def _edu_assess(re_, je):
    n = lambda x: EDU_NAME.get(int(x), "?")
    if np.isnan(je):
        return {"status": "not_specified_in_jd", "resume_level": None if np.isnan(re_) else n(re_), "required_level": None,
                "detail": "JD does not state an education requirement."}
    if np.isnan(re_):
        return {"status": "unknown_missing_info", "resume_level": None, "required_level": n(je),
                "detail": f"JD asks for {n(je)} or above; no degree found in resume. "
                          "Missing information, not a confirmed mismatch."}
    if re_ >= je:
        return {"status": "meets", "resume_level": n(re_), "required_level": n(je),
                "detail": f"Resume shows {n(re_)}; JD asks for {n(je)}."}
    return {"status": "confirmed_shortfall", "resume_level": n(re_), "required_level": n(je),
            "detail": f"Resume shows {n(re_)}; JD asks for {n(je)}."}

def _error(msg):
    return {"status": "error", "error": msg, "score": None, "suitability": None, "matched_skills": [],
            "missing_mandatory_requirements": [], "missing_information": [], "experience_assessment": None,
            "qualification_assessment": None, "explanation": msg, "warnings": [msg],
            "score_meaning": SCORE_MEANING}

def predict(resume, job_description):
    if not isinstance(resume, str) or not isinstance(job_description, str) \
            or not resume.strip() or not job_description.strip():
        return _error("Both resume and job_description must be non-empty text.")
    if len(resume.split()) < 15 or len(job_description.split()) < 8:
        msg = "Input too short to evaluate reliably (need >= 15 words of resume and >= 8 words of job description)."
        return {"status": "insufficient_information", "score": None, "suitability": None,
                "matched_skills": [], "missing_mandatory_requirements": [],
                "missing_information": [{"item": "input", "detail": msg}],
                "experience_assessment": None, "qualification_assessment": None,
                "explanation": msg + " This is missing information, not a confirmed mismatch.",
                "warnings": [msg], "score_meaning": SCORE_MEANING}
    art = _load(); vocab = art["vocab"]
    rp = profile_resume(resume, vocab); jp = profile_jd(job_description, vocab)
    f = combine(rp, jp)
    R = art["tfidf"].transform([clean_resume(resume)]); J = art["tfidf"].transform([jp["clean"]])
    f["tfidf_cos"] = float(R.multiply(J).sum())
    X = pd.DataFrame([f])[art["cols"]]
    p = art["model"].predict_proba(X)[0]                      # classes 0,1,2 = No/Potential/Good
    score = float(100 * (0.5 * p[1] + p[2]))
    t1, t2 = art.get("thresholds", (40, 60))
    label = LABELS[0 if score < t1 else (1 if score < t2 else 2)]

    rs, js = rp["skills"], jp["skills"]
    mand, opt = _split_requirements(jp["clean"], vocab)
    mand -= DENY; opt -= DENY
    matched = sorted((rs & js) - DENY)
    verifiable = len(rs) >= 5
    status = "not_found_in_resume" if verifiable else "unverifiable_resume_lists_few_skills"
    missing = [{"requirement": s, "type": "skill", "status": status} for s in sorted(mand - rs)]
    info = []

    exp = _exp_assess(rp["years"], jp["req_years"]); edu = _edu_assess(rp["edu"], jp["req_edu"])
    for key, a, name in [("experience", exp, "experience"), ("education", edu, "education")]:
        if a["status"] == "confirmed_shortfall":
            missing.append({"requirement": name, "type": name, "status": "confirmed_shortfall", "detail": a["detail"]})
        elif a["status"] == "unknown_missing_info":
            info.append({"item": name, "detail": a["detail"]})
    if not verifiable:
        info.append({"item": "skills", "detail": "Few recognizable skills in resume; skill gaps cannot be confirmed."})

    warnings = []
    if len(resume.split()) < 100: warnings.append("Resume is very short; prediction is low-evidence.")
    if len(job_description.split()) < 30: warnings.append("Job description is very short; prediction is low-evidence.")
    if len(js) < 3: warnings.append("Few recognized skills in the JD; skill matching is unreliable.")
    if len(rs) < 3: warnings.append("Few recognized skills in the resume; skill matching is unreliable.")
    warnings.append("Skills outside the learned vocabulary are not detected (see limitations).")
    low = any("low-evidence" in w or "unreliable" in w for w in warnings) or max(p) < 0.5

    cov = f"{len(matched)} of {len(js)}" if js else "0 of 0"
    expl = [f"Score {score:.0f}/100 -> {label}. Model probabilities: unsuitable {p[0]:.2f}, partial {p[1]:.2f}, suitable {p[2]:.2f}.",
            f"Matched {cov} recognized JD skills (text similarity {f['tfidf_cos']:.2f}).",
            exp["detail"], edu["detail"]]
    if missing:
        expl.append("Missing/likely gaps: " + ", ".join(m["requirement"] for m in missing[:8]) + ".")
    if info:
        expl.append("Could not verify: " + ", ".join(i["item"] for i in info) + " (missing information, not mismatch).")

    return {"status": "ok", "score": round(score, 1), "suitability": label,
            "class_probabilities": {"unsuitable": round(float(p[0]), 3), "partial": round(float(p[1]), 3), "suitable": round(float(p[2]), 3)},
            "confidence": {"level": "low" if low else "normal", "top_class_probability": round(float(max(p)), 3)},
            "matched_skills": matched,
            "missing_mandatory_requirements": missing, "missing_information": info,
            "optional_skills_not_found": sorted(opt - rs)[:15],
            "experience_assessment": exp, "qualification_assessment": edu,
            "explanation": " ".join(expl), "warnings": warnings, "score_meaning": SCORE_MEANING}
