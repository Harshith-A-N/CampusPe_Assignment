import json
import streamlit as st
from pypdf import PdfReader
from predict import predict

st.set_page_config(page_title="Resume–JD Matcher", layout="wide")
st.title("Resume ↔ Job Description Suitability")

def pdf_text(f):
    try:
        return "\n".join((p.extract_text() or "") for p in PdfReader(f).pages)
    except Exception:
        return ""

c1, c2 = st.columns(2)
with c1:
    up = st.file_uploader("Resume (PDF)", type=["pdf"])
    resume = st.text_area("...or paste resume text", height=260)
    if up is not None:
        ext = pdf_text(up)
        if ext.strip():
            resume = ext
            st.caption(f"Extracted {len(ext.split())} words from the PDF.")
        else:
            st.warning("No text could be extracted (scanned PDF?). Please paste the text instead.")
with c2:
    jd = st.text_area("Job description", height=345)

if st.button("Evaluate", type="primary"):
    out = predict(resume, jd)
    if out["status"] != "ok":
        st.warning(out["explanation"])
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Matching score (0-100)", out["score"])
        m2.metric("Suitability", out["suitability"])
        m3.metric("Confidence", out["confidence"]["level"])
        st.info(out["explanation"])
        a, b = st.columns(2)
        with a:
            st.subheader("Matched skills"); st.write(", ".join(out["matched_skills"]) or "None found")
            st.subheader("Experience"); st.write(out["experience_assessment"]["detail"])
            st.subheader("Qualification"); st.write(out["qualification_assessment"]["detail"])
        with b:
            st.subheader("Missing mandatory requirements")
            for r in out["missing_mandatory_requirements"] or []:
                st.write(f"- **{r['requirement']}** ({r['status'].replace('_', ' ')})")
            if not out["missing_mandatory_requirements"]:
                st.write("None detected")
            st.subheader("Missing information (not a mismatch)")
            for i in out["missing_information"] or []:
                st.write(f"- **{i['item']}**: {i['detail']}")
            if not out["missing_information"]:
                st.write("None")
        for w in out["warnings"]:
            st.caption("⚠ " + w)
        with st.expander("Score meaning"): st.write(out["score_meaning"])
    with st.expander("Raw JSON output"): st.code(json.dumps(out, indent=2))