import re
import pypdf
import spacy
from sentence_transformers import SentenceTransformer, util

try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    import spacy.cli
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

COMMON_SKILLS = {
    "python", "java", "c++", "c#", "javascript", "typescript", "html", "css", "sql", "nosql",
    "mongodb", "postgresql", "mysql", "react", "angular", "vue", "django", "flask", "fastapi",
    "machine learning", "deep learning", "data science", "nlp", "computer vision", "tensorflow",
    "pytorch", "scikit-learn", "pandas", "numpy", "matplotlib", "seaborn", "docker", "kubernetes",
    "aws", "azure", "gcp", "git", "github", "ci/cd", "rest api", "linux", "tableau", "power bi"
}

def extract_text_from_pdf(pdf_file) -> str:
    reader = pypdf.PdfReader(pdf_file)
    extracted_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            extracted_text += text + "\n"
    return extracted_text.strip()

def extract_contact_info(text: str) -> dict:
    """Extract candidate name, email, and phone number accurately."""
    
    # --- 1. PHONE NUMBER EXTRACTION ---
    # Regex designed to capture full 10-12 digit numbers (with or without +91 / dashes / spaces)
    phone_pattern = r'(?:\+?91[\-\s]?)?[6-9]\d{9}'
    phone_matches = re.findall(phone_pattern, text)
    
    if phone_matches:
        phone_match = phone_matches[0]
    else:
        # Fallback for general international / standard formatted numbers
        fallback_pattern = r'\+?\d{1,3}[\s\-]?\(?\d{2,5}\)?[\s\-]?\d{3,5}[\s\-]?\d{3,5}'
        fallback_matches = re.findall(fallback_pattern, text)
        # Keep only matches that have at least 10 actual digits
        valid_phones = [p for p in fallback_matches if len(re.sub(r'\D', '', p)) >= 10]
        phone_match = valid_phones[0] if valid_phones else "Not Found"

    # --- 2. EMAIL EXTRACTION ---
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    emails = re.findall(email_pattern, text)
    email_match = emails[0] if emails else "Not Found"

    # --- 3. CANDIDATE NAME EXTRACTION ---
    # Take non-empty lines from the top section of the resume
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    candidate_name = "Candidate"
    
    if lines:
        # Look at the first 3 lines (where names almost always sit)
        for line in lines[:3]:
            # Skip lines that contain email, phone numbers, or common section titles
            if "@" in line or re.search(r'\d{5,}', line) or "resume" in line.lower() or "curriculum" in line.lower():
                continue
            
            # Use spaCy on just this clean line
            doc = nlp(line)
            person_ents = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
            
            if person_ents:
                candidate_name = person_ents[0]
                break
            else:
                # If spaCy doesn't label it, but line is short (1-4 words), it's likely the candidate's name
                words = line.split()
                if 1 <= len(words) <= 4 and not any(char.isdigit() for char in line):
                    candidate_name = line
                    break

    return {
        "name": candidate_name,
        "email": email_match,
        "phone": phone_match
    }

def extract_skills(text: str) -> set:
    lowered_text = text.lower()
    found_skills = set()
    for skill in COMMON_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, lowered_text):
            found_skills.add(skill.title())
    return found_skills

def calculate_similarity(resume_text: str, jd_text: str, model_name: str = 'all-MiniLM-L6-v2') -> float:
    model = SentenceTransformer(model_name)
    embedding_resume = model.encode(resume_text, convert_to_tensor=True)
    embedding_jd = model.encode(jd_text, convert_to_tensor=True)
    cosine_score = util.cos_sim(embedding_resume, embedding_jd)
    return round(float(cosine_score[0][0]) * 100, 2)