import os
import re
import json
import logging
from typing import Any
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import PyPDF2
from google import genai

# ---------------------------
# Configuration
# ---------------------------
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"pdf"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

# Hardcoded API key (for local testing only)
API_KEY = "AIzaSyAaFjQjt7t9X6JggOCHgC5Mcdj7zgLotRE"
client = genai.Client(api_key=API_KEY)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("talentai_ats")

# ---------------------------
# Helpers
# ---------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(pdf_path: str) -> str:
    text = []
    try:
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text.append(page_text)
        return "\n".join(text)
    except Exception as e:
        logger.exception("PDF extraction failed: %s", e)
        return ""

def _find_json_snippet(text: str) -> str:
    m = re.search(r"(\{(?:.|\n)*\}|\[(?:.|\n)*\])", text)
    if m:
        return m.group(1)
    return text

def call_model(prompt: str, model: str = "gemini-2.5-flash") -> str:
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt
        )
        text = getattr(response, "text", None) or (response.content if hasattr(response, "content") else str(response))
        return text
    except Exception as e:
        logger.exception("Model call failed: %s", e)
        raise

def parse_json_from_model(text: str) -> Any:
    if not text:
        return None
    text = re.sub(r"```(?:json)?\n?", "", text).replace("```", "")
    snippet = _find_json_snippet(text)
    try:
        return json.loads(snippet)
    except Exception:
        try:
            cleaned = snippet.replace("\n", " ")
            cleaned = re.sub(r",\s*}", "}", cleaned)
            cleaned = re.sub(r",\s*]", "]", cleaned)
            cleaned = cleaned.replace("'", '"')
            return json.loads(cleaned)
        except Exception:
            return text

def ensure_list(v):
    if isinstance(v, list):
        return v
    if isinstance(v, str) and v.strip() == "":
        return []
    if isinstance(v, str):
        return [s.strip() for s in re.split(r",|\n|;", v) if s.strip()]
    return []

# ---------------------------
# Prompt templates (curly braces escaped)
# ---------------------------
RESUME_PARSE_PROMPT = """
You are a resume parser. Given the resume text below, extract the main sections and output a JSON object:

{{
  "skills": ["skill 1", "skill 2", ...],
  "experience_summary": "one or two sentence summary",
  "education": ["degree - school - year", ...],
  "tools_and_technologies": ["tech1", "tech2", ...]
}}

Resume text:
\"\"\"{resume_text}\"\"\"

Return only valid JSON.
"""

JD_PARSE_PROMPT = """
You are a job description parser. Given the JD below, extract and output a JSON object:

{{
  "required_skills": ["skill1", "skill2", ...],
  "responsibilities": ["responsibility 1", "responsibility 2", ...],
  "preferred_qualifications": ["pref 1", "pref 2", ...]
}}

Job Description:
\"\"\"{jd_text}\"\"\"

Return only valid JSON.
"""

ATS_MATCH_PROMPT = """
You are an Applicant Tracking System. Compare the parsed resume and parsed job description (both provided as JSON).
Produce and return ONLY a JSON object with the following shape:

{{
  "match_score": 0-100 (integer),
  "summary": "short executive summary (1-2 sentences)",
  "matching_skills": ["skill1", "skill2", ...],
  "missing_skills": ["skillX", "skillY", ...],
  "strengths": ["strength 1", "strength 2", ...],
  "suggestions": ["concrete suggestion 1", "concrete suggestion 2", ...]
}}

Resume JSON:
{parsed_resume_json}

Job Description JSON:
{parsed_jd_json}

Return only valid JSON.
"""

# ---------------------------
# Serve index.html
# ---------------------------
@app.route("/", methods=["GET"])
def index():
    return send_from_directory(".", "index.html")

# ---------------------------
# ATS analyze endpoint
# ---------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    if "resume" not in request.files:
        return jsonify({"error": "Resume PDF is required"}), 400

    resume_file = request.files["resume"]
    if resume_file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not allowed_file(resume_file.filename):
        return jsonify({"error": "Only PDF uploads are allowed"}), 400

    jd_text = request.form.get("job_description", "").strip()
    if not jd_text:
        return jsonify({"error": "Job description is required"}), 400

    filename = secure_filename(resume_file.filename)
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    try:
        resume_file.save(saved_path)
    except Exception as e:
        logger.exception("Failed to save uploaded file: %s", e)
        return jsonify({"error": "Failed to save file"}), 500

    resume_text = extract_text_from_pdf(saved_path)
    if not resume_text:
        return jsonify({"error": "Could not extract text from PDF — is it a scanned image PDF?"}), 400

    # Parse resume
    try:
        prompt = RESUME_PARSE_PROMPT.format(resume_text=resume_text)
        raw_resume_resp = call_model(prompt)
        parsed_resume = parse_json_from_model(raw_resume_resp)
    except Exception as e:
        logger.exception("Resume parsing error: %s", e)
        return jsonify({"error": "Resume parsing failed"}), 500

    # Parse JD
    try:
        prompt = JD_PARSE_PROMPT.format(jd_text=jd_text)
        raw_jd_resp = call_model(prompt)
        parsed_jd = parse_json_from_model(raw_jd_resp)
    except Exception as e:
        logger.exception("JD parsing error: %s", e)
        return jsonify({"error": "Job description parsing failed"}), 500

    parsed_resume_json = parsed_resume if isinstance(parsed_resume, (dict, list)) else {"raw_text": raw_resume_resp}
    parsed_jd_json = parsed_jd if isinstance(parsed_jd, (dict, list)) else {"raw_text": raw_jd_resp}

    # ATS matching
    try:
        prompt = ATS_MATCH_PROMPT.format(
            parsed_resume_json=json.dumps(parsed_resume_json, ensure_ascii=False, indent=2),
            parsed_jd_json=json.dumps(parsed_jd_json, ensure_ascii=False, indent=2),
        )
        raw_ats_resp = call_model(prompt)
        parsed_ats = parse_json_from_model(raw_ats_resp)
    except Exception as e:
        logger.exception("ATS matching error: %s", e)
        return jsonify({"error": "ATS matching failed"}), 500

    if not isinstance(parsed_ats, dict):
        return jsonify({
            "parsed_resume": parsed_resume_json,
            "parsed_job_description": parsed_jd_json,
            "ats_result": {"raw": raw_ats_resp}
        }), 200

    match_score = parsed_ats.get("match_score", parsed_ats.get("score", 0))
    try:
        match_score = int(match_score)
    except Exception:
        match_score = 0

    summary = parsed_ats.get("summary", "") or ""
    matching_skills = ensure_list(parsed_ats.get("matching_skills") or parsed_ats.get("matches"))
    missing_skills = ensure_list(parsed_ats.get("missing_skills") or parsed_ats.get("gaps") or parsed_ats.get("missing"))
    suggestions = ensure_list(parsed_ats.get("suggestions") or parsed_ats.get("recommendations") or parsed_ats.get("improvements"))
    strengths = ensure_list(parsed_ats.get("strengths", []))

    response_payload = {
        "parsed_resume": parsed_resume_json,
        "parsed_job_description": parsed_jd_json,
        "ats_result": {
            "match_score": match_score,
            "summary": summary,
            "matching_skills": matching_skills,
            "missing_skills": missing_skills,
            "strengths": strengths,
            "suggestions": suggestions
        },
        "match_score": match_score,
        "summary": summary,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "suggestions": suggestions
    }

    return jsonify(response_payload), 200

# ---------------------------
# Run Flask
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True, port=8080)