import os
import spacy
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm # For progress bar

# Load the English SpaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("SpaCy model 'en_core_web_sm' not found. Please run: python -m spacy download en_core_web_sm")
    exit()

def extract_text_from_pdf(pdf_path):
    """
    Extracts text from a PDF file.

    Args:
        pdf_path (str): The path to the PDF file.

    Returns:
        str: The extracted text, or an empty string if an error occurs.
    """
    text = ""
    try:
        with open(pdf_path, 'rb') as f:
            reader = PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
    return text

def preprocess_text(text):
    text = str(text) if text else ""   # ✅ Fix for None issue
    doc = nlp(text.lower())

    tokens = [
        token.lemma_ for token in doc
        if not token.is_stop and not token.is_punct and token.is_alpha
    ]
    return " ".join(tokens)

def vectorize_texts(corpus):
    """
    Vectorizes a corpus of texts using TF-IDF.

    Args:
        corpus (list): A list of preprocessed text strings.

    Returns:
        tuple: A tuple containing:
            - sklearn.feature_extraction.text.TfidfVectorizer: The fitted TF-IDF vectorizer.
            - scipy.sparse.csr_matrix: The TF-IDF matrix.
    """
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, tfidf_matrix

def score_resume(resume_vector, job_desc_vector, feature_names):
    # Cosine similarity
    similarity_score = cosine_similarity(resume_vector, job_desc_vector)[0][0]

    # Top keywords from job description
    job_desc_tfidf_scores = zip(feature_names, job_desc_vector.data)
    top_keywords = sorted(job_desc_tfidf_scores, key=lambda x: x[1], reverse=True)[:20]
    top_keyword_names = [word for word, score in top_keywords]

    # Extract words present in resume
    resume_feature_indices = resume_vector.nonzero()[1]
    resume_words = [feature_names[i] for i in resume_feature_indices]

    # Keyword match score
    keyword_match_score = 0
    for keyword in top_keyword_names:
        if keyword in resume_words:
            keyword_match_score += 1

    max_keywords = len(top_keyword_names) if top_keyword_names else 1
    normalized_keyword_score = (keyword_match_score / max_keywords) * 0.2

    final_score = (similarity_score * 0.8 + normalized_keyword_score) * 100
    return round(final_score, 2)


def rank_resumes(resumes_data, job_description):
    """
    Ranks resumes against a job description.

    Args:
        resumes_data (list): A list of dictionaries, each with 'filename' and 'text' of a resume.
        job_description (str): The raw text of the job description.

    Returns:
        list: A list of dictionaries, each containing 'filename', 'score', and 'original_text',
              sorted by score in descending order.
    """
    if not resumes_data:
        return []

    preprocessed_job_desc = preprocess_text(job_description)

    corpus = [preprocess_text(data['text']) for data in tqdm(resumes_data, desc="Preprocessing Resumes")]
    corpus.append(preprocessed_job_desc) 

    vectorizer, tfidf_matrix = vectorize_texts(corpus)
    feature_names = vectorizer.get_feature_names_out()

    job_desc_vector = tfidf_matrix[-1] 
    resume_vectors = tfidf_matrix[:-1] 

    ranked_candidates = []
    for i, resume_data in enumerate(tqdm(resumes_data, desc="Scoring Resumes")):
        resume_vector = resume_vectors[i]
        score = score_resume(resume_vector, job_desc_vector, feature_names)
        ranked_candidates.append({
            'filename': resume_data['filename'],
            'score': score,
            'original_text': resume_data['text']
        })

    ranked_candidates.sort(key=lambda x: x['score'], reverse=True)
    return ranked_candidates

if __name__ == '__main__':
    # Create dummy PDF files for testing
    if not os.path.exists("resumes"):
        os.makedirs("resumes")

    with open("resumes/resume_john_doe.pdf", "w") as f:
        f.write("This is a dummy PDF for John Doe. He has experience in Python, Flask, Machine Learning, and NLP.")
    with open("resumes/resume_jane_smith.pdf", "w") as f:
        f.write("This is a dummy PDF for Jane Smith. She is good at web development, JavaScript, and React.")
    with open("resumes/resume_bob_johnson.pdf", "w") as f:
        f.write("This is a dummy PDF for Bob Johnson. He has strong skills in Python, Data Science, and SpaCy.")

    job_description_example = """
    We are looking for a highly skilled AI Engineer with expertise in Python, Machine Learning,
    Natural Language Processing (NLP), and Flask. Experience with SpaCy and scikit-learn is a plus.
    """

    resumes_dir = "resumes"
    all_resumes_data = []

    for filename in os.listdir(resumes_dir):
        if filename.endswith(".pdf"):
            filepath = os.path.join(resumes_dir, filename)
            text = extract_text_from_pdf(filepath)
            if text:
                all_resumes_data.append({'filename': filename, 'text': text})

    if all_resumes_data:
        print("\nRanking resumes...")
        ranked_results = rank_resumes(all_resumes_data, job_description_example)

        print("\n--- Ranked Candidates ---")
        for candidate in ranked_results:
            print(f"File: {candidate['filename']}, Score: {candidate['score']:.2f}")
    else:
        print("No PDF resumes found in the 'resumes' directory or text extraction failed.")

