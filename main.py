from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vectorizer import retriever

# Model pulled from Ollama, you can update with whatever model you are currently using
model = OllamaLLM(model = "llama3.2")

agent_template = """
You are an well known professor in Machine Learning Operations and you need to help your students with some questions.

Here is some relevant information about the subject: {Subject_Content}

Here is the question from your student: {Student_Question}

"""

prompt = ChatPromptTemplate.from_template(agent_template)
chain = prompt | model

# Starting Prompting
while True:
    print("\n\n--------------------------------------------")
    Student_Question = input('Please ask your question (Enter "q" to stop the agent): ')
    print("\n\n")
    if Student_Question == "q":
        break

    # Retrieving Documents From Chroma
    Subject_Content = retriever.invoke(Student_Question)
    result = chain.invoke({
        "Subject_Content" : Subject_Content, 
        "Student_Question" : Student_Question
    })

    # Output
    print(result)