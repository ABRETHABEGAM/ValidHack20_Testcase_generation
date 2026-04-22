import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.embedding_model import model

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

class PDFKnowledgeBase:
    def __init__(self):
        self.pdf_db = chromadb.PersistentClient(path="./embeddings/pdf_knowledge")
        self.pdf_collection = self.pdf_db.get_or_create_collection("pdf_content")
        self.model = model
    
    def process_pdf_content(self, pdf_text, pdf_name="default"):
        """Process PDF content and store as embeddings"""
        # Enhanced text cleaning for better encoding handling
        import re
        
        # Handle encoding issues more robustly
        try:
            # Ensure text is properly encoded
            if isinstance(pdf_text, bytes):
                pdf_text = pdf_text.decode('utf-8', errors='ignore')
            else:
                pdf_text = str(pdf_text)
        except:
            pdf_text = str(pdf_text)
        
        # Remove all non-ASCII characters more aggressively
        pdf_text = re.sub(r'[^\x00-\x7F]+', '', pdf_text)
        
        # Remove any remaining problematic characters
        problematic_chars = ['"', '"', ''', ''', '–', '—', '…', '•', '©', '®', '™', '°', '±', '≤', '≥', '≠', '∞', '∑', '∏', '∫', '∆', '∇', '∂', '√', '∛', '∜']
        for char in problematic_chars:
            pdf_text = pdf_text.replace(char, '')
        
        # Clean up extra whitespace and line breaks
        pdf_text = re.sub(r'\s+', ' ', pdf_text)
        pdf_text = re.sub(r'\n\s*\n', '\n', pdf_text)
        pdf_text = pdf_text.strip()
        
        # Ensure we have valid content
        if len(pdf_text) < 50:
            print(f"⚠️ Text too short after cleaning: {len(pdf_text)} characters")
            return 0
        
        # Split into meaningful chunks
        chunks = self.split_into_chunks(pdf_text)
        
        # Clear existing content for this PDF
        try:
            existing_docs = self.pdf_collection.get(where={"pdf_name": pdf_name})
            if existing_docs["ids"]:
                self.pdf_collection.delete(ids=existing_docs["ids"])
        except:
            pass
        
        # Store chunks with embeddings
        chunks_stored = 0
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) > 20:  # Only store meaningful chunks
                try:
                    chunk_embedding = self.model.encode(chunk).tolist()
                    
                    self.pdf_collection.add(
                        ids=[f"{pdf_name}_chunk_{i}"],
                        embeddings=[chunk_embedding],
                        metadatas=[{
                            "pdf_name": pdf_name,
                            "chunk_text": chunk,
                            "chunk_length": len(chunk),
                            "chunk_index": i
                        }]
                    )
                    chunks_stored += 1
                except Exception as e:
                    print(f"Error storing chunk {i}: {e}")
                    continue
        
        print(f"Processed {chunks_stored} chunks from {pdf_name}")
        return chunks_stored
    
    def split_into_chunks(self, text, chunk_size=500, overlap=50):
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk = ' '.join(chunk_words)
            chunks.append(chunk)
        
        return chunks
    
    def get_relevant_content(self, user_story, pdf_name="default", max_results=5):
        """Get relevant PDF content for user story"""
        # Create embedding for user story
        story_embedding = self.model.encode(user_story).tolist()
        
        # Search for relevant chunks
        results = self.pdf_collection.query(
            query_embeddings=[story_embedding],
            n_results=max_results,
            where={"pdf_name": pdf_name}
        )
        
        # Extract relevant content
        relevant_content = []
        if results["metadatas"] and results["metadatas"][0]:
            for metadata in results["metadatas"][0]:
                relevant_content.append(metadata.get("chunk_text", ""))
        
        return relevant_content
    
    def get_pdf_summary(self, pdf_name="default"):
        """Get summary of PDF content including project title"""
        try:
            docs = self.pdf_collection.get(where={"pdf_name": pdf_name})
            if docs["metadatas"]:
                total_chunks = len(docs["metadatas"])
                total_chars = sum(m.get("chunk_length", 0) for m in docs["metadatas"])
                
                # Extract project title from first chunk (usually contains title)
                project_title = "Unknown Project"
                if docs["metadatas"]:
                    first_chunk = docs["metadatas"][0].get("chunk_text", "")
                    lines = first_chunk.split('\n')
                    for line in lines[:5]:  # Check first 5 lines for title
                        line = line.strip()
                        if len(line) > 10 and len(line) < 100 and not line.lower().startswith(('the', 'this', 'document', 'user', 'guide')):
                            # Likely a title
                            project_title = line
                            break
                
                return {
                    "pdf_name": pdf_name,
                    "total_chunks": total_chunks,
                    "total_characters": total_chars,
                    "project_title": project_title,
                    "status": "loaded"
                }
        except:
            pass
        
        return {
            "pdf_name": pdf_name,
            "total_chunks": 0,
            "total_characters": 0,
            "status": "not_loaded"
        }
    
    def is_pdf_loaded(self, pdf_name="default"):
        """Check if PDF is loaded"""
        summary = self.get_pdf_summary(pdf_name)
        return summary["status"] == "loaded"

# Global instance
pdf_knowledge = PDFKnowledgeBase()
