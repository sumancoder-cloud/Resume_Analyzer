<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=220&color=0:0ea5e9,100:22c55e&text=Resume%20Screening%20System&fontColor=ffffff&fontSize=44&fontAlignY=40&desc=NLP-based%20Candidate%20Ranking%20Platform&descAlignY=62" alt="Resume Screening System Banner" />

<img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=600&size=20&pause=900&color=0EA5E9&center=true&vCenter=true&width=900&lines=Upload+Multiple+Resumes+%E2%9E%9C+Get+Ranked+Candidates;NER+%2B+POS+Tagging+%2B+TF-IDF+Cosine+Similarity;Built+with+Python%2C+Flask%2C+spaCy%2C+scikit-learn" alt="Typing Animation" />

<p>
	<img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
	<img src="https://img.shields.io/badge/Flask-Web%20App-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
	<img src="https://img.shields.io/badge/NLP-spaCy%20%2B%20scikit--learn-0EA5E9?style=for-the-badge" alt="NLP" />
	<img src="https://img.shields.io/badge/Status-Active-22c55e?style=for-the-badge" alt="Status" />
</p>

</div>

# Resume Screening System

A web application that screens multiple resumes against a single job description and produces a ranked candidate list.

## Overview

This project uses NLP techniques to compare candidate resumes with job requirements and identify the best matches.

Implemented techniques:
- Named Entity Recognition (NER)
- POS tagging summary
- TF-IDF with cosine similarity (semantic similarity)
- Skills, role, and experience scoring

The final ranking combines structured fit score and semantic similarity for each candidate.

## Animated Highlights

- Dynamic banner header for quick project branding
- Typing animation shows core workflow and NLP techniques
- Bold badge strip for stack and status visibility

## Key Features

- Upload multiple PDF resumes in one run
- Paste one job description
- Automatic ranked candidate output
- Detailed score breakdown per candidate
- Keyword match and missing keyword insights
- Suggestions for improving resume-job alignment
- Drag-and-drop multi-file upload UI

## Tech Stack

- Python
- Flask
- spaCy
- scikit-learn
- NumPy
- PyMuPDF
- HTML, CSS, JavaScript
- Bootstrap, Chart.js

## Project Structure

- app.py: Flask routes and screening workflow
- main.py: app entry point
- nlp_processor.py: NLP extraction and similarity utilities
- scoring_engine.py: weighted scoring logic
- templates/: Jinja templates for upload and results pages
- static/: frontend assets
- uploads/: temporary resume storage during processing

## How It Works

1. User uploads one or more resume PDFs.
2. User pastes the target job description.
3. System extracts resume text from PDFs.
4. NLP pipeline extracts skills, entities, roles, and POS patterns.
5. Similarity and fit scores are computed.
6. Candidates are sorted and displayed as a ranked list.

## Scoring Logic

- Skills score: overlap between resume and job skills
- Role score: relevance between extracted role/title terms
- Experience score: years + education match
- Semantic score: cosine similarity on TF-IDF vectors
- Final rank score: weighted blend of fit score and semantic score

## Installation

### Prerequisites

- Python 3.11+
- pip

### Setup

```bash
# 1) Clone
# git clone <your-repo-url>
# cd Resume_Analyzer

# 2) (Optional) create venv
python -m venv .venv

# 3) Activate venv (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 4) Install dependencies
pip install -r requirements.txt

# 5) Download spaCy model (recommended)
python -m spacy download en_core_web_sm

# 6) Run
python main.py
```

Open: http://127.0.0.1:5000

## Usage

1. Open the home page.
2. Upload multiple PDF resumes.
3. Paste the full job description.
4. Click Rank Candidates.
5. Review ranked table and NLP insights.

## API Endpoints

- GET /: Upload page
- POST /analyze: Resume screening and ranking
- GET /sample-jd: Returns a sample job description

## Notes

- Only PDF resumes are supported.
- Recommended input is text-based PDFs (not scanned images).
- Max file size is 16 MB per file.

## Troubleshooting

### spaCy model error

```bash
python -m spacy download en_core_web_sm
```

### PDF text extraction issue

Use text-based PDFs. Scanned image PDFs may not extract clean text.

### Git push 403 (permission denied)

This usually means the authenticated GitHub account does not have write access to the remote repository. Push with an authorized account/token, or change origin to your own repository.

## Author

- T Suman Yadav (sumancoder-cloud)

## License

This project is licensed under the MIT License. See LICENSE.
