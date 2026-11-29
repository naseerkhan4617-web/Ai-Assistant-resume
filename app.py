"""ATS Resume Checker - Streamlit + Google Gemini Flash.

Upload a resume (PDF, DOCX or TXT), optionally paste a job description,
and get an ATS score with concrete suggestions for improvement.
"""

import json
import os
import re
import time
from io import BytesIO

import streamlit as st
from docx import Document
from google import genai
from google.genai import types
from pypdf import PdfReader

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
DEFAULT_MODEL = "gemini-3.8-flash"  # change via the GEMINI_MODEL secret/env var
FALLBACK_MODELS = "gemini-flash-latest"  # comma-separated; override with GEMINI_FALLBACK_MODELS
RETRIES_PER_MODEL = 3
RETRY_DELAY_SECONDS = 2  # doubles after each failed attempt
TRANSIENT_CODES = {429, 500, 502, 503, 504}
MAX_RESUME_CHARS = 15000
MAX_JD_CHARS = 6000
MIN_RESUME_CHARS = 100

SECTION_NAMES = [
    "Contact Info",
    "Summary/Objective",
    "Experience",
    "Education",
    "Skills",
    "Keywords",
    "Formatting & Readability",
]

PROMPT_TEMPLATE = """You are an expert ATS (Applicant Tracking System) analyst and professional resume reviewer.

Evaluate the resume below{jd_clause}. Be honest, specific and strict: do not inflate the score.

Scoring guidance:
- 90-100: excellent, ready to submit
- 75-89: good, minor fixes needed
- 55-74: average, clear improvements needed
- below 55: weak, major rework needed
Consider: standard section headings, contact details, quantified achievements, action verbs,
keyword relevance{jd_keywords}, skills coverage, consistent dates, length, and readability
(note that the text was extracted from a file, so ignore odd line breaks).

Return ONLY valid JSON (no markdown, no commentary) with exactly this structure:
{{
  "ats_score": <integer 0-100>,
  "summary": "<2-3 sentence overall assessment>",
  "section_scores": {{
    {section_lines}
  }},
  "strengths": ["<short point>", "..."],
  "weaknesses": ["<short point>", "..."],
  "missing_keywords": ["<keyword or skill>", "..."],
  "formatting_issues": ["<short point>", "..."],
  "improvements": [
    {{
      "area": "<section or topic>",
      "issue": "<what is wrong>",
      "suggestion": "<what to do>",
      "example": "<a rewritten example line, or empty string>"
    }}
  ]
}}
Each section score is an integer 0-100. Give 3-6 strengths, 3-6 weaknesses and 5-8 improvements.
Use only information that appears in the resume; never invent experience.

{jd_block}RESUME:
\"\"\"
{resume}
\"\"\"
"""


# ----------------------------------------------------------------------------
# File parsing
# ----------------------------------------------------------------------------
def extract_text(file_name: str, data: bytes) -> str:
    """Extract plain text from PDF, DOCX or TXT bytes."""
    name = file_name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise ValueError("This PDF is password protected.")
