import os
import logging
from flask import Flask, render_template, request, flash, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
from werkzeug.middleware.proxy_fix import ProxyFix
import fitz  # PyMuPDF
from nlp_processor import NLPProcessor
from scoring_engine import ScoringEngine

# Configure logging
logging.basicConfig(level=logging.DEBUG)

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key-change-in-production")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize NLP processor and scoring engine
nlp_processor = NLPProcessor()
scoring_engine = ScoringEngine()

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(file_path):
    """Extract text from PDF using PyMuPDF."""
    try:
        doc = fitz.open(file_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text.strip()
    except Exception as e:
        logging.error(f"Error extracting text from PDF: {str(e)}")
        return None

@app.route('/')
def index():
    """Render the main upload form."""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Process one or more resumes against a job description and return ranked results."""
    try:
        # Check if file is uploaded
        if 'resume' not in request.files:
            flash('No resume file uploaded', 'error')
            return redirect(url_for('index'))

        files = request.files.getlist('resume')
        job_description = request.form.get('job_description', '').strip()

        # Validate inputs
        valid_files = [f for f in files if f and f.filename]
        if not valid_files:
            flash('Please upload at least one resume PDF', 'error')
            return redirect(url_for('index'))

        if not job_description:
            flash('Job description is required', 'error')
            return redirect(url_for('index'))

        # Analyze job description once
        logging.debug("Processing job description with NLP...")
        jd_analysis = nlp_processor.analyze_text(job_description, text_type='job_description')

        candidates = []
        skipped_files = []

        for file in valid_files:
            if not allowed_file(file.filename):
                skipped_files.append(file.filename)
                continue

            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            try:
                resume_text = extract_text_from_pdf(file_path)
            finally:
                if os.path.exists(file_path):
                    os.remove(file_path)

            if not resume_text:
                skipped_files.append(filename)
                continue

            resume_analysis = nlp_processor.analyze_text(resume_text, text_type='resume')
            score_data = scoring_engine.calculate_job_fit_score(resume_analysis, jd_analysis)
            suggestions = scoring_engine.generate_suggestions(resume_analysis, jd_analysis, score_data)

            semantic_similarity = nlp_processor.calculate_text_similarity(resume_text, job_description)
            semantic_score = round(semantic_similarity * 100)

            # Final ranking score blends structured scoring with semantic similarity.
            final_score = round((score_data['overall_score'] * 0.8) + (semantic_score * 0.2))

            candidates.append({
                'filename': filename,
                'overall_score': score_data['overall_score'],
                'semantic_score': semantic_score,
                'final_score': final_score,
                'skill_score': score_data['skill_score'],
                'role_score': score_data['role_score'],
                'experience_score': score_data['experience_score'],
                'matched_keywords': score_data['matched_keywords'],
                'missing_keywords': score_data['missing_keywords'],
                'suggestions': suggestions,
                'resume_keywords': resume_analysis['keywords'],
                'entities': resume_analysis['named_entities'][:10],
                'pos_summary': resume_analysis['pos_summary']
            })

        if not candidates:
            flash('No valid text-based PDF resumes were processed. Please upload readable PDF files.', 'error')
            return redirect(url_for('index'))

        # Highest ranked candidate first.
        ranked_candidates = sorted(candidates, key=lambda c: c['final_score'], reverse=True)
        top_candidate = ranked_candidates[0]

        if skipped_files:
            flash(f"Skipped {len(skipped_files)} file(s): {', '.join(skipped_files[:5])}", 'error')

        results_data = {
            'candidate_count': len(ranked_candidates),
            'ranked_candidates': ranked_candidates,
            'top_candidate': top_candidate,
            'jd_keywords': jd_analysis['keywords'],
            'jd_entities': jd_analysis['named_entities'][:10],
            'jd_pos_summary': jd_analysis['pos_summary']
        }

        return render_template('results.html', results=results_data)

    except Exception as e:
        logging.error(f"Error during analysis: {str(e)}")
        flash('An error occurred during analysis. Please try again.', 'error')
        return redirect(url_for('index'))

@app.route('/sample-jd')
def sample_jd():
    """Return a sample job description."""
    sample = {
        'job_description': """We are looking for a skilled Python Developer to join our team. The ideal candidate will have experience with web development using Flask or Django, and proficiency in Python programming.

Requirements:
- 3+ years of experience in Python development
- Strong knowledge of web frameworks (Flask, Django)
- Experience with databases (PostgreSQL, MySQL)
- Familiarity with version control (Git)
- Knowledge of REST APIs and microservices
- Experience with testing frameworks (pytest, unittest)

Responsibilities:
- Develop and maintain web applications using Python
- Collaborate with cross-functional teams
- Write clean, maintainable code
- Participate in code reviews
- Troubleshoot and debug applications

Nice to have:
- Experience with cloud platforms (AWS, Azure)
- Knowledge of containerization (Docker)
- Familiarity with CI/CD pipelines"""
    }
    return jsonify(sample)

@app.route('/export-pdf')
def export_pdf():
    """Export results as PDF (simple print-friendly version)."""
    # For now, just redirect to print; in production, use a library like ReportLab
    return render_template('results.html', results=request.args.to_dict(), print_mode=True)
