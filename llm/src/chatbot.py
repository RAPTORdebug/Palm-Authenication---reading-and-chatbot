from llm.src.search_rag import RAGSearch

class PalmChatbot:

    def __init__(self, rag_search, left_analysis, right_analysis):
        self.rag = rag_search

        self.palm_data = {
            "left_palm": left_analysis,
            "right_palm": right_analysis
        }

        self.chat_history = []

    @staticmethod
    def _extract_text(content):
        """Convert Gemini response content into a string."""

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            return "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
            )

        return str(content)

    def ask_question(self, question):

        if not question or not question.strip():
            return "Please enter a question."

        # Retrieve relevant palmistry knowledge
        results = self.rag.vectorstore.query(
            question,
            top_k=4
        )

        context_parts = []

        for result in results:
            metadata = result.get("metadata", {})

            text = metadata.get("text", "")
            source = metadata.get("source", {})

            if text.strip():
                context_parts.append(
                    f"Source: {source}\n"
                    f"Content: {text}"
                )

        context = "\n\n".join(
            dict.fromkeys(context_parts)
        )

        # include recent conversation history
        history = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in self.chat_history[-6:]
        )

        prompt = f"""
You are a helpful palmistry knowledge assistant.

Answer the user's questions using:
1. The provided palm analysis.
2. The retrieved knowledge base.
3. The previous conversation, when relevant.

IMPORTANT RULES:

- Separate computer vision observations from traditional palmistry beliefs.
- Use only the retrieved knowledge for traditional palmistry interpretations.
- Do not invent interpretations when the knowledge base
  does not provide sufficient information.
- Explain measurements accurately.
- Detection confidence represents model detection confidence,
  not personality or prediction accuracy.
- If a line was not detected, explain that the model did not
  detect it. Do not claim that the line is physically absent.
- Never provide medical diagnoses or predict lifespan,
  health conditions, wealth, career success, or relationship outcomes.
- Explain that palmistry is a cultural tradition and is not
  scientifically validated.
- Answer naturally and clearly.
- If the question is unrelated to palmistry or the palm analysis,
  politely explain the chatbot's scope.

USER'S PALM ANALYSIS:

{self.palm_data}

RETRIEVED KNOWLEDGE:

{context if context.strip() else "No relevant knowledge was retrieved."}

PREVIOUS CONVERSATION:

{history if history else "No previous conversation."}

CURRENT QUESTION:

{question}

ANSWER:
"""

        response = self.rag.llm.invoke(prompt)

        answer = self._extract_text(response.content)

        # Store conversation
        self.chat_history.append({
            "role": "user",
            "content": question
        })

        self.chat_history.append({
            "role": "assistant",
            "content": answer
        })

        return answer
