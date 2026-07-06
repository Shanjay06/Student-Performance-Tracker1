from rag_chatbot import SECEChatbot, print_response

if __name__ == "__main__":
    bot = SECEChatbot()
    print("SECE RAG Chatbot — type 'exit' to quit\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not query:
            continue
        response = bot.ask(query)
        print_response(response)
