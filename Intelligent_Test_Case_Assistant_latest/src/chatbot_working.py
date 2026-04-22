import json, ollama
from src.pdf_knowledge import pdf_knowledge

# 1️⃣  ──>  accept user_query here
def generate_tc_for_story(story_dict, user_query:str, app_name="default"):
    """Return ONE formatted test case that answers the user's question using PDF knowledge."""
    story_text = json.dumps(story_dict, ensure_ascii=False, indent=2)
    
    # Get relevant knowledge from PDF (highest priority)
    pdf_content = pdf_knowledge.get_relevant_content(
        f"{user_query} {story_dict.get('name', '')} {story_dict.get('description', '')}", 
        app_name
    )
    
    # Get relevant knowledge from user guide (secondary)
    relevant_knowledge = knowledge_base.get_relevant_knowledge(
        f"{user_query} {story_dict.get('name', '')} {story_dict.get('description', '')}", 
        app_name
    )
    
    # Get application context
    app_context = knowledge_base.get_app_context(app_name)
    
    # Extract UI patterns and terminology
    ui_patterns = []
    key_terms = []
    pdf_context = ""
    
    # Process PDF content (highest priority)
    if pdf_content:
        pdf_context = "\n📚 RELEVANT CONTENT FROM UPLOADED PDF:\n"
        for i, content in enumerate(pdf_content[:3], 1):  # Top 3 relevant chunks
            pdf_context += f"PDF Section {i}: {content}\n"
    
    # Process user guide knowledge
    if relevant_knowledge:
        for knowledge in relevant_knowledge:
            if knowledge.get("type") == "ui_pattern":
                ui_patterns.append(knowledge.get("section_text", ""))
    
    if app_context:
        key_terms = app_context.get("key_terms", [])
    
    # Default patterns for general applications
    step_patterns = ["click", "navigate", "enter", "submit", "scroll", "hover", "select", "configure", "access"]
    patterns = ", ".join(step_patterns)
    
    # Build comprehensive context for the AI
    knowledge_context = ""
    if pdf_context:
        knowledge_context += pdf_context + "\n"
    
    if ui_patterns:
        knowledge_context += f"\n📚 RELEVANT UI PATTERNS FROM USER GUIDE:\n"
        for i, pattern in enumerate(ui_patterns[:2], 1):  # Top 2 patterns
            knowledge_context += f"Pattern {i}: {pattern}\n"
    
    if key_terms:
        knowledge_context += f"\n🔑 KEY TERMINOLOGY: {', '.join(key_terms[:8])}\n"

    prompt = f"""
You are a **principal QA engineer** with 15+ years of experience
testing software applications.

You have been provided with the application's PDF documentation and user guide. Use this specific knowledge to create accurate test cases that match the actual application behavior and requirements.

{knowledge_context}

USER STORY TO TEST:
{story_text}

GOAL
• Produce ONE gold-standard functional test case that fully covers the user story
  and **all** Acceptance Criteria.
• Include at least **3–5 CRITICAL corner cases** (high-risk, negative, edge, security, or
  usability scenarios) **within the same test case**.
• Use specific {project_type} terminology and UI patterns FROM THE PDF AND USER GUIDE
• Reference actual UI elements, navigation flows, and requirements mentioned in the PDF
• Ensure test steps are relevant to the specific functionality described in the user story

OUTPUT RULES  — STRICT
1. No markdown, code fences, or JSON.
2. Generate test cases in this exact table format with these columns:

Step Order | Procedure | Expected Outcome
---|---|---
1 | <specific action using elements from project guide> | <expected result>
2 | <next action> | <expected result>
3 | <continue with validation steps> | <expected result>

3. **Include comprehensive test coverage:**
   - Main functionality steps
   - Validation steps (checking tabs, buttons, status)
   - Error handling scenarios
   - Edge cases and boundary conditions
   - Security/permission checks

4. **Use specific project terminology and UI elements** from the uploaded project guide PDF  

REFERENCE MATERIAL
USER QUESTION:  
{user_query}

USER STORY (verbatim JSON):  
{story_text}
"""

    reply = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system",
             "content": "You answer QA questions with precise, exhaustive test cases."},
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0.2}
    )
    return reply["message"]["content"]


import re

NEGATIVE_PATTERNS = (
    r"\b(do\s*not|don't|dont|no|skip)\s+(generate|create|write|make)\s+test\s+cases?\b",
    r"\b(no|skip)\s+test\s+cases?\b",
    r"\b(stop|cancel)\s+generation\b",
)

def is_negative_prompt(prompt: str) -> bool:
    """True when user clearly says 'don’t generate test case(s)'."""
    text = prompt.lower()
    return any(re.search(p, text) for p in NEGATIVE_PATTERNS)

def detect_project_type(user_query, story_text=""):
    """Detect project type from user query and story content."""
    query_lower = user_query.lower()
    story_lower = story_text.lower()
    combined_text = f"{query_lower} {story_lower}"
    
    # Desktop indicators
    desktop_keywords = ["desktop", "application", "windows app", "mac app", "linux app", 
                       "double-click", "right-click", "install", "executable", ".exe", 
                       "dashboard", "configure", "settings", "menu", "toolbar"]
    
    # Mobile indicators  
    mobile_keywords = ["mobile", "app", "ios", "android", "phone", "tablet", "tap", "swipe", "pinch"]
    
    # API indicators
    api_keywords = ["api", "endpoint", "request", "response", "json", "rest", "microservice"]
    
    # Embedded indicators
    embedded_keywords = ["embedded", "iot", "device", "sensor", "hardware", "firmware"]
    
    # Check for project type
    if any(keyword in combined_text for keyword in desktop_keywords):
        return "desktop"
    elif any(keyword in combined_text for keyword in mobile_keywords):
        return "mobile"
    elif any(keyword in combined_text for keyword in api_keywords):
        return "api"
    elif any(keyword in combined_text for keyword in embedded_keywords):
        return "embedded"
    else:
        return "web"  # default

def retrieve_parsed_test_cases(user_query, app_name="default"):
    """Retrieve parsed test cases based on user query"""
    # Load parsed test cases
    test_cases = load_parsed_test_cases(app_name)
    
    if not test_cases:
        return []
    
    # Simple keyword matching for now
    query_lower = user_query.lower()
    relevant_cases = []
    
    for test_case in test_cases:
        title_lower = test_case.get('title', '').lower()
        
        # Check if query matches title or content
        if any(keyword in title_lower for keyword in query_lower.split()) or \
           any(keyword in title_lower for keyword in ['delete', 'account', 'performance', 'intel', 'boost'] if keyword in query_lower):
            relevant_cases.append(test_case)
    
    # If no specific matches, return all cases
    if not relevant_cases and len(test_cases) <= 5:
        relevant_cases = test_cases
    
    return relevant_cases

def format_test_case_for_display(test_case):
    """Format a single test case for display"""
    output = f"Test Case: {test_case['id']} - {test_case['title']}\n\n"
    output += f"Preconditions: {test_case['preconditions']}\n\n"
    
    output += "Main Flow:\n"
    for i, step in enumerate(test_case['main_flow'], 1):
        output += f"step{i}: {step['action']}\n"
        output += f"Expected outcome: {step['expected_outcome']}\n"
    
    output += "\nCorner Cases:\n"
    for i, corner_case in enumerate(test_case['corner_cases'], 1):
        output += f"Corner case {i}: {corner_case['title']}\n"
        for j, step in enumerate(corner_case['steps'], 1):
            output += f"step{j}: {step['action']}\n"
            output += f"Expected outcome: {step['expected_outcome']}\n"
        if i < len(test_case['corner_cases']):
            output += "\n"
    
    return output

def generate_test_case_from_project_guide(user_query, app_name="default"):
    """Generate test cases directly from project guide knowledge."""
    
    # Get relevant knowledge from PDF
    pdf_content = pdf_knowledge.get_relevant_content(user_query, app_name)
    
    # Build knowledge context
    knowledge_context = ""
    if pdf_content:
        knowledge_context += "\n📚 RELEVANT CONTENT FROM PROJECT GUIDE:\n"
        for i, content in enumerate(pdf_content[:5], 1):  # Top 5 relevant chunks
            knowledge_context += f"Section {i}: {content}\n"
    
    prompt = f"""
You are a **principal QA engineer** with 15+ years of experience testing software applications.

You have been provided with the application's project guide documentation. Use this specific knowledge to create accurate test cases that match the actual application behavior and requirements.

{knowledge_context}

USER REQUEST FOR NEW FEATURE:
{user_query}

TASK:
Generate comprehensive test cases for the requested new feature using the project guide knowledge.

OUTPUT RULES — STRICT:
1. Generate test cases in this EXACT markdown table format:

| Step Order | Procedure | Expected Outcome |
|---|---|---|
| 1 | <specific action using elements from project guide> | <expected result> |
| 2 | <next action> | <expected result> |
| 3 | <continue with validation steps> | <expected result> |
| 4 | <add edge case test> | <expected result> |

2. **CRITICAL: Must use proper markdown table syntax:**
   - Start with `| Step Order | Procedure | Expected Outcome |`
   - Use `|---|---|---|` for separator
   - Each row must start and end with `|`
   - Use `|` between columns

3. **Include comprehensive test coverage:**
   - Main functionality steps
   - Validation steps (checking tabs, buttons, status, settings)
   - Edge cases and boundary conditions

4. **Use specific project terminology and UI elements** from the uploaded project guide
5. Reference actual navigation flows and UI patterns mentioned in the guide
"""

    reply = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system",
             "content": "You are an expert QA engineer who generates detailed test cases based on project documentation."},
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0.2}
    )
    return reply["message"]["content"]

def chat_with_testbot(user_query, app_name="default"):
    if is_negative_prompt(user_query):
        return "Okay, no test case will be generated for that request."

    # Check if we have project guide knowledge loaded
    pdf_status = pdf_knowledge.get_pdf_summary(app_name)
    if pdf_status["status"] != "loaded":
        return "⚠️ Please upload and train the model with your project guide first before generating test cases."

    # Generate test cases directly from project guide knowledge
    return generate_test_case_from_project_guide(user_query, app_name)


if __name__ == "__main__":
    query = input("Ask your QA question: ")
    print(chat_with_testbot(query))
