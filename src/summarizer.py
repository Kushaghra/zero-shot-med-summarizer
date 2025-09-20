from langchain import PromptTemplate, LLMChain
# from langchain.llms import OpenAI  # <-- Remove or comment out this line
from langchain_openai import OpenAI
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
import re

def build_prompt():
    return PromptTemplate(
        input_variables=["report"],
        template=(
            "You are a medical expert. Extract and summarize the following from the report:\n"
            "1. Patient Details (Name, Age, Sex):\n"
            "2. Medical History:\n"
            "3. Current Condition:\n"
            "4. Prescriptions (if any):\n\n"
            "Suggestions you would like to give:\n{report}"
    )

def extract_relevant_sections(report_text):
    import re
    # Extract patient details
    patient_details = re.findall(r"(Full name of patient:.*?Age of patient:.*?years old)", report_text, re.DOTALL)
    # Extract medical history
    medical_history = re.findall(r"(Patient’s clinical history:.*?\. )", report_text, re.DOTALL)
    # Extract current condition
    current_condition = re.findall(r"(Findings from physical examination.*?\. )", report_text, re.DOTALL)
    # Extract prescriptions/diagnosis
    diagnosis = re.findall(r"(Diagnosis:.*?)(?:SECTION|\n-)", report_text, re.DOTALL)
    
    # Combine and truncate if needed
    sections = [
        patient_details[0] if patient_details else "",
        medical_history[0] if medical_history else "",
        current_condition[0] if current_condition else "",
        diagnosis[0] if diagnosis else ""
    ]
    # Limit total length
    summary_input = "\n\n".join(sections)[:3000]  # 3000 characters max
    return summary_input if summary_input.strip() else report_text[:3000]

def summarize_report(report_text, knowledge_docs=None):
    llm = OpenAI(temperature=0.1, model="gpt-4o")
    relevant_text = extract_relevant_sections(report_text)
    if knowledge_docs:
        # Optional: build RAG retriever from medical knowledgebase
        embeddings = OpenAIEmbeddings()
        db = FAISS.from_texts(knowledge_docs, embeddings)
        retriever = db.as_retriever()
        chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
        result = chain.run(relevant_text)
    else:
        chain = LLMChain(llm=llm, prompt=build_prompt())
        result = chain.run({"report": relevant_text})
    return result