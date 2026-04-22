import streamlit as st
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.chatbot_working import chat_with_testbot
from src.pdf_knowledge import pdf_knowledge

def extract_text_from_file(uploaded_file, file_type):
    """Simple text extraction from uploaded files"""
    if file_type == "pdf":
        import fitz  # PyMuPDF
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    else:  # txt file
        return uploaded_file.read().decode('utf-8', errors='ignore')

st.set_page_config(page_title="Intelligent Test Case Assistant", layout="wide")
st.title("Intelligent Test Case Assistant")

# Default application name
app_name = "test_app"

# ── Sidebar: Project Setup ──
st.sidebar.header("Project Setup")

# Project Title input
project_title_input = st.sidebar.text_input(
    "Project Title",
    placeholder="Enter project title..."
)

# Project Guide upload (multiple files)
project_guide_files = st.sidebar.file_uploader(
    "Project Guide",
    type=["pdf", "txt", "csv", "xlsx", "xls", "html", "json"],
    help="Upload one or more files to train the assistant.",
    accept_multiple_files=True
)

# Show Train Model button only when files are uploaded
if project_guide_files:
    st.sidebar.caption(f"{len(project_guide_files)} file(s) selected")
    train_clicked = st.sidebar.button("Train Model", use_container_width=True)
else:
    train_clicked = False

if train_clicked:
    st.session_state["training_status"] = "training"
    with st.sidebar.spinner("Model is learning project requirements..."):
        try:
            total_chunks = 0
            total_files = 0
            failed_files = []

            for uploaded_file in project_guide_files:
                file_type = uploaded_file.name.split(".")[-1].lower()

                if file_type == "pdf":
                    guide_text = extract_text_from_file(uploaded_file, "pdf")
                elif file_type == "txt":
                    guide_text = uploaded_file.read().decode('utf-8', errors='ignore')
                elif file_type in ["csv", "xlsx", "xls"]:
                    import pandas as pd
                    df = pd.read_csv(uploaded_file) if file_type == "csv" else pd.read_excel(uploaded_file)
                    guide_text = ""
                    for _, row in df.iterrows():
                        for col in df.columns:
                            guide_text += f"{col}: {row.get(col, '')}\n"
                        guide_text += "---\n"
                elif file_type == "html":
                    from bs4 import BeautifulSoup
                    soup = BeautifulSoup(uploaded_file.read().decode('utf-8', errors='ignore'), 'html.parser')
                    guide_text = soup.get_text(separator='\n', strip=True)
                elif file_type == "json":
                    import json
                    data = json.loads(uploaded_file.read().decode('utf-8', errors='ignore'))
                    def json_to_text(obj, indent=0):
                        text = ""
                        if isinstance(obj, dict):
                            for key, value in obj.items():
                                text += "  " * indent + f"{key}: "
                                text += "\n" + json_to_text(value, indent + 1) if isinstance(value, (dict, list)) else f"{value}\n"
                        elif isinstance(obj, list):
                            for item in obj:
                                text += "  " * indent + "- "
                                text += "\n" + json_to_text(item, indent + 1) if isinstance(item, (dict, list)) else f"{item}\n"
                        return text
                    guide_text = json_to_text(data)
                else:
                    guide_text = uploaded_file.read().decode('utf-8', errors='ignore')

                chunks = pdf_knowledge.process_pdf_content(guide_text, app_name)
                if chunks > 0:
                    total_chunks += chunks
                    total_files += 1
                else:
                    failed_files.append(uploaded_file.name)

            if total_files > 0:
                st.session_state["training_status"] = "ready"
                st.session_state["trained_project_title"] = project_title_input or "Untitled Project"
                st.session_state["trained_file_count"] = total_files
                if failed_files:
                    st.sidebar.warning(f"Could not process: {', '.join(failed_files)}")
            else:
                st.session_state["training_status"] = "failed"
                st.sidebar.error("No valid content could be processed from the uploaded files.")

        except Exception as e:
            st.session_state["training_status"] = "failed"
            st.sidebar.error(f"An error occurred during training: {str(e)}")

# ── Training Status Display ──
st.sidebar.markdown("---")
# Initialize session state for training
if "training_status" not in st.session_state:
    st.session_state["training_status"] = "not_started"

# Check training status and display appropriate message
session_status = st.session_state.get("training_status", "not_started")

if session_status == "ready":
    st.sidebar.success("Ready for Test Case Generation")
elif session_status == "failed":
    st.sidebar.error("Training failed. Please re-upload and try again.")
elif session_status == "training":
    st.sidebar.info("Training in progress...")
else:
    st.sidebar.warning("Not Ready - Please upload a project guide and train the model.")

if "messages" not in st.session_state:
    st.session_state.messages = []
    
# Store app name in session
st.session_state.app_name = app_name

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Acceptance Criteria Upload Section
st.caption("Add your requirements document to generate comprehensive test cases")
acceptance_file = st.file_uploader(
    "Browse file",
    type=["csv", "xlsx", "xls", "pdf", "txt"],
    help="Upload acceptance criteria or user stories"
)

if acceptance_file:
    file_type = acceptance_file.name.split(".")[-1].lower()
    
    with st.spinner(f"Processing {file_type.upper()} file..."):
        try:
            if file_type == "pdf":
                criteria_text = extract_text_from_file(acceptance_file, "pdf")
            elif file_type == "txt":
                criteria_text = acceptance_file.read().decode('utf-8', errors='ignore')
            elif file_type in ["csv", "xlsx", "xls"]:
                import pandas as pd
                df = pd.read_csv(acceptance_file) if file_type == "csv" else pd.read_excel(acceptance_file)
                
                criteria_text = ""
                for _, row in df.iterrows():
                    criteria_text += f"ID: {row.get('id', row.get('story_no', ''))}\n"
                    criteria_text += f"Title: {row.get('title', row.get('name', ''))}\n"
                    criteria_text += f"Description: {row.get('description', '')}\n"
                    criteria_text += f"Acceptance Criteria: {row.get('acceptance_criteria', '')}\n"
                    criteria_text += "---\n"
            
            # Store acceptance criteria for test case generation
            chunks_processed = pdf_knowledge.process_pdf_content(criteria_text, app_name)
            
            if chunks_processed > 0:
                st.success(f"Successfully processed {chunks_processed} requirements!")
                st.info("You can now generate test cases based on the uploaded acceptance criteria.")
            else:
                st.error("No valid content could be processed from the uploaded file.")
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

user_query = st.chat_input("Ask about test cases...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
    
    # Generate test cases using the trained model
    response = chat_with_testbot(user_query, st.session_state.app_name)
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.session_state["last_response"] = response
    
    with st.chat_message("assistant"):
        st.markdown(response)

    # Download button for generated test cases
    if "last_response" in st.session_state:
        st.download_button(
            label="📥 Download Test Cases",
            data=response,
            file_name="generated_test_cases.txt",
            mime="text/plain"
        )
