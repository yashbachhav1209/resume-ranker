from flask import Flask, render_template, request, session, send_file
import os

import pandas as pd
from datetime import datetime
from werkzeug.utils import secure_filename
import tempfile
import json 


import processor as rp

app = Flask(__name__)
app.secret_key = 'your_super_secret_key_here_for_session_management' # Change this in production!

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['ALLOWED_EXTENSIONS'] = {'pdf'}

def allowed_file(filename):
    """Checks if the file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Renders the main upload page."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_resumes():
    """Handles resume uploads and triggers the ranking process."""
    if 'resumes[]' not in request.files:
        return "No resume files part", 400
    if 'job_description' not in request.form:
        return "No job description provided", 400

    files = request.files.getlist('resumes[]')
    job_description = request.form['job_description']

    if not files or job_description.strip() == "":
        return "Please upload at least one resume and provide a job description.", 400

    resumes_data_for_processing = []
    temp_files = [] 

    for file in files:
        if file and allowed_file(file.filename):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                file.save(tmp.name)
                filepath = tmp.name
                temp_files.append(filepath) # Add to list for cleanup

            extracted_text = rp.extract_text_from_pdf(filepath)
            if extracted_text:
                resumes_data_for_processing.append({
                    'filename': secure_filename(file.filename), # Use original filename for display
                    'text': extracted_text,
                    'filepath': filepath # Store temp path for potential future use or debugging
                })
            else:
                print(f"Warning: Could not extract text from {file.filename}")
        else:
            print(f"Warning: Skipped unsupported file type: {file.filename}")

    for f_path in temp_files:
        if os.path.exists(f_path):
            os.remove(f_path)

    if not resumes_data_for_processing:
        return "No valid PDF resumes were processed. Please ensure files are PDFs and not empty.", 400

    try:
        ranked_results = rp.rank_resumes(resumes_data_for_processing, job_description)

        # Store results in session for download later
        session['ranked_results'] = json.dumps(ranked_results)
        session['job_description'] = job_description

        # Render the results page
        return render_template('results.html', ranked_results=ranked_results, job_description=job_description)

    except Exception as e:
        print(f"An error occurred during ranking: {e}")
        return f"An error occurred during ranking: {e}", 500

@app.route('/download_report')
def download_report():
    """Generates and provides a CSV report of the ranked resumes."""
    ranked_results_json = session.get('ranked_results')
    job_description = session.get('job_description', 'N/A')

    if not ranked_results_json:
        return redirect(url_for('index')) # Redirect if no results are in session

    ranked_results = json.loads(ranked_results_json)

    # Prepare data for DataFrame
    report_data = []
    for candidate in ranked_results:
        report_data.append({
            'Resume Filename': candidate['filename'],
            'Ranking Score': candidate['score'],
            'Job Description Provided': job_description,
            'Full Resume Text (for reference)': candidate['original_text']
        })

    df = pd.DataFrame(report_data)

    # Create a temporary file for the CSV report
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix=".csv", encoding='utf-8') as tmp_csv:
        csv_filepath = tmp_csv.name
        df.to_csv(csv_filepath, index=False)

    # Generate a timestamped filename for the download
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    download_filename = f"HR_Resume_Report_{timestamp}.csv"

    return_file = send_file(csv_filepath, as_attachment=True, download_name=download_filename, mimetype='text/csv')
    @return_file.call_on_close
    def cleanup():
        os.remove(csv_filepath)

    return return_file

if __name__ == '__main__':
    app.run(debug=True)

