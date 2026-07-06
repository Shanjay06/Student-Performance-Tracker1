from rag_chatbot import SECEChatbot, print_response

SAMPLE_QUESTIONS = [
    "What is the TNEA code for Sri Eshwar College of Engineering?",
    "Which departments are available at SECE?",
    "How can I apply for admission to SECE in 2025?",
    "What research facilities does SECE offer?",
    "What placement support does SECE provide to students?",
]

if __name__ == "__main__":
    bot = SECEChatbot()
    for question in SAMPLE_QUESTIONS:
        response = bot.ask(question)
        print_response(response)
