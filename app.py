import streamlit as st
from parser import (
    extract_text_from_pdf,
    extract_contact_info,
    extract_skills,
    calculate_similarity
)

# Page configuration for a wide, centered layout
st.set_page_config(
    page_title="Smart Resume Parser",
    page_icon="🧠",
    layout="wide",
)

# --- 1. Custom CSS Styling (Replicating the Image Design) ---
st.markdown("""
<style>
    /* Main background to dark */
    .stApp {
        background-color: #0F172A; /* Slate 900 */
        color: #F1F5F9;
    }

    /* Target headers and standard text color */
    h1, h2, h3, p, label, .stMarkdown {
        color: #F1F5F9 !important;
    }

    /* 2-Column Container styling */
    [data-testid="stHorizontalBlock"] {
        gap: 2rem;
        margin-top: 2rem;
    }

    /* Card Styling (Common to both Upload and JD boxes) */
    [data-testid="column"] {
        background-color: #1E293B; /* Slate 800 */
        border-radius: 16px;
        padding: 2.5rem !important;
        border: 1px solid #334155;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
    }

    /* Title Section (Matching the Image) */
    .header-container {
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-title {
        font-size: 2.7rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #94A3B8 !important; /* Slate 400 */
        font-weight: 400;
    }

    /* Icon styling for the main brain icon */
    .brain-icon {
        color: #A855F7; /* Purple 500 */
        font-size: 3rem;
        margin-bottom: 1rem;
    }

    /* Component Header Styling (Upload/JD sections) */
    .comp-header {
        display: flex;
        align-items: center;
        gap: 1rem;
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 2rem;
    }

    /* Input areas (Textarea and Fileuploader) dark styling */
    .stTextArea textarea, [data-testid="stFileUploadDropzone"] {
        background-color: #0F172A !important;
        border: 1px dashed #475569 !important;
        border-radius: 12px !important;
        color: #F1F5F9 !important;
    }
    
    /* JD Placeholder color */
    .stTextArea textarea::placeholder {
        color: #64748B !important;
    }

    /* Adjust file uploader subtext */
    [data-testid="stFileUploadDropzone"] p {
        color: #94A3B8 !important;
    }

    /* Main Analyze Button Styling (Matching the Image Gradient) */
    div.stButton > button {
        background: linear-gradient(90deg, #F06292 0%, #FF8A65 100%);
        color: white !important;
        font-size: 1.4rem;
        font-weight: 700;
        padding: 1rem 2rem;
        border-radius: 12px;
        border: none;
        width: 100%;
        margin-top: 2rem;
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        opacity: 0.9;
        box-shadow: 0 4px 15px rgba(240, 98, 146, 0.4);
        transform: translateY(-1px);
    }
    
    /* Icon styling for badges */
    .badge {
        display: inline-block;
        padding: 6px 12px;
        margin: 4px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-resume { background-color: #E0F2FE; color: #0369A1; border: 1px solid #BAE6FD; }
    .badge-match { background-color: #DCFCE7; color: #15803D; border: 1px solid #BBF7D0; }
    .badge-missing { background-color: #FEE2E2; color: #B91C1C; border: 1px solid #FECACA; }

</style>
""", unsafe_allow_html=True)

# --- 2. Title and Header (Matching Image Exactly) ---
st.markdown('''
<div class="header-container">
    <div style="display: flex; align-items: center; justify-content: center; gap: 15px;">
        <span style="font-size: 3rem;">🧠</span>
        <span class="main-title">Smart Resume Parser & Skill Gap Analyzer</span>
    </div>
    <p class="sub-title">Automated Applicant Tracking System (ATS) matching candidates to job requirements using Natural Language Processing</p>
</div>
''', unsafe_allow_html=True)


# --- 3. Main Input Section (2-Columns) ---
col1, col2 = st.columns(2)

with col1:
    # 1.1 Custom Header for Upload
    st.markdown('<div class="comp-header"><span style="color:#F59E0B">📄</span> Upload Resume</div>', unsafe_allow_html=True)
    
    # 1.2 Native Streamlit Uploader Integrated into Design
    uploaded_file = st.file_uploader(
        "Upload a PDF resume",
        type=["pdf"],
        help="Supports PDF format only. Max 200MB.",
        label_visibility="collapsed" # Hides native label to use custom header
    )

with col2:
    # 2.1 Custom Header for JD
    st.markdown('<div class="comp-header"><span style="color:#3B82F6">📝</span> Job Description</div>', unsafe_allow_html=True)
    
    # 2.2 Native Streamlit Text Area Integrated into Design
    job_description = st.text_area(
        "Paste target job requirements",
        height=190,
        placeholder="Paste target job requirements here...",
        label_visibility="collapsed" # Hides native label to use custom header
    )


# --- 4. Main Action Button ---
analyze_clicked = st.button("✨ Analyze Compatibility", type="primary")


# --- 5. Integrated Analysis and Results Section (Connecting to parser.py) ---
st.markdown("<br>", unsafe_allow_html=True)

if analyze_clicked:
    if uploaded_file is None:
        st.warning("⚠️ Please upload a candidate PDF resume first.")
    elif not job_description.strip():
        st.warning("⚠️ Please provide a target Job Description.")
    else:
        with st.spinner("⚡ Running Semantic NLP Extraction & BERT Cosine Embeddings..."):
            # Call backend parser functions
            resume_text = extract_text_from_pdf(uploaded_file)
            contact_info = extract_contact_info(resume_text)
            resume_skills = extract_skills(resume_text)
            jd_skills = extract_skills(job_description)
            match_score = calculate_similarity(resume_text, job_description)
            
            missing_skills = jd_skills - resume_skills
            matching_skills = jd_skills.intersection(resume_skills)

        st.success("Analysis Complete!")
        st.divider()

# --- Display Metrics & ATS Compatibility Progress ---
        st.subheader("👤 Candidate Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Name", contact_info["name"])
        m2.metric("Email", contact_info["email"])
        m3.metric("Phone", contact_info["phone"])
        m4.metric("ATS Match Score", f"{match_score}%")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- Enhanced ATS Progress Bar with Percentage Label ---
        prog_col1, prog_col2 = st.columns([8, 2])
        
        with prog_col1:
            st.write("**Overall Semantic Compatibility Progress**")
            # Streamlit progress accepts values between 0.0 and 1.0
            st.progress(match_score / 100.0)
            
        with prog_col2:
            st.markdown(f"<h2 style='text-align: center; color: #F06292; margin-top: 10px;'>{match_score}%</h2>", unsafe_allow_html=True)

        st.divider()

        # Skill Gap with upgraded badge UI
        st.subheader("📊 Skill Gap Analysis")
        col_s1, col_s2, col_s3 = st.columns(3)

        with col_s1:
            st.markdown("### 📌 Skills in Resume")
            if resume_skills:
                badges = "".join([f'<span class="badge badge-resume">{s}</span>' for s in sorted(resume_skills)])
                st.markdown(badges, unsafe_allow_html=True)
            else:
                st.info("No skills detected.")

        with col_s2:
            st.markdown("### ✅ Matched Skills")
            if matching_skills:
                badges = "".join([f'<span class="badge badge-match">{s}</span>' for s in sorted(matching_skills)])
                st.markdown(badges, unsafe_allow_html=True)
            else:
                st.info("No matches.")

        with col_s3:
            st.markdown("### ⚠️ Missing Skills (Gap)")
            if missing_skills:
                badges = "".join([f'<span class="badge badge-missing">{s}</span>' for s in sorted(missing_skills)])
                st.markdown(badges, unsafe_allow_html=True)
            else:
                st.success("No missing required skills!")