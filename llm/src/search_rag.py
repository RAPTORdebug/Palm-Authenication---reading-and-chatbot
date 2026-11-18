import os
from dotenv import load_dotenv
from llm.src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq
from llm.src.prompts import PALM_ANALYSIS_PROMPT

load_dotenv()

class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "openai/gpt-oss-20b"):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from llm.src.data_loader import load_documents
            docs = load_documents()
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()

        groq_api_key = os.getenv("API_KEY")
        if not groq_api_key:
            raise ValueError("API_KEY not found in .env file")

        self.llm = ChatGroq(api_key=groq_api_key, model=llm_model)
        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:

        results = self.vectorstore.query(query, top_k=top_k)

        context_parts = []

        for i, result in enumerate(results, start=1):

            metadata = result.get("metadata", {})

            text = metadata.get("text", "")
            source_metadata = metadata.get("source", {})

            source_file = source_metadata.get("source", "Unknown source")
            page = source_metadata.get("page", "Unknown page")

            context_parts.append(
                f"""
    SOURCE {i}
    File: {source_file}
    Page: {page}

    Content:
    {text}
    """
            )

        context = "\n\n".join(context_parts)

        if not context.strip():
            return "No relevant documents found."

        prompt = f"""
    You are a palmistry knowledge assistant.

    Answer the user's question using the provided knowledge base context.

    If the context does not contain sufficient information,
    say that the knowledge base does not provide enough information.

    Do not invent information.

    Question:
    {query}

    Retrieved Knowledge:
    {context}

    Answer:
    """

        response = self.llm.invoke(prompt)

        return response.content

    def analyze_palm_features(self, left_analysis, right_analysis):
        palm_data = {
            "left_palm": left_analysis,
            "right_palm": right_analysis
        }

        # Retrieve relevant knowledge for each detected line
        queries = [
            "Traditional palmistry interpretations of the heart line",
            "Traditional palmistry interpretations of the head line",
            "Traditional palmistry interpretations of the life line",
            "Traditional palmistry interpretations of the fate line"
        ]

        context_parts = []

        for query in queries:

            results = self.vectorstore.query(query, top_k=3)

            for result in results:

                metadata = result.get("metadata", {})

                if metadata:
                    text = metadata.get("text", "")
                    source = metadata.get("source", {})

                    context_parts.append(
                        f"Source: {source}\n{text}"
                    )

        context = "\n\n".join(context_parts)

        prompt = f"""
            {PALM_ANALYSIS_PROMPT}

            PALM FEATURES:

            {palm_data}

            RETRIEVED KNOWLEDGE:

            {context}
            """

        response = self.llm.invoke(prompt)

        return response.content

# if __name__ == "__main__":
#     rag_search = RAGSearch()
#     query = "What does the heart line represent?"
#     summary = rag_search.search_and_summarize(query, top_k=3)
#     print("Summary:", summary)

if __name__ == "__main__":

    rag_search = RAGSearch()

    left_analysis = {
        "fate": {
            "status": "not_detected_by_model"
        },
        "head": {
            "status": "detected",
            "confidence": 0.9982,
            "curvature_degrees": 33.58,
            "length_pixels": 339.4,
            "normalised_length": 0.3535,
            "straightness": 0.983
        },
        "heart": {
            "status": "detected",
            "confidence": 0.9986,
            "curvature_degrees": 35.71,
            "length_pixels": 332.6,
            "normalised_length": 0.3465,
            "straightness": 0.9791
        },
        "life": {
            "status": "detected",
            "confidence": 0.9909,
            "curvature_degrees": 63.64,
            "length_pixels": 426.41,
            "normalised_length": 0.4442,
            "straightness": 0.9357
        }
    }

    right_analysis = {
        "fate": {
            "status": "not_detected_by_model"
        },
        "head": {
            "status": "detected",
            "confidence": 0.9993,
            "curvature_degrees": 17.27,
            "length_pixels": 423.42,
            "normalised_length": 0.4411,
            "straightness": 0.9963
        },
        "heart": {
            "status": "detected",
            "confidence": 0.9939,
            "curvature_degrees": 40.9,
            "length_pixels": 416.33,
            "normalised_length": 0.4337,
            "straightness": 0.9757
        },
        "life": {
            "status": "detected",
            "confidence": 0.9912,
            "curvature_degrees": 53.51,
            "length_pixels": 451.13,
            "normalised_length": 0.4699,
            "straightness": 0.9592
        }
    }

    report = rag_search.analyze_palm_features(
        left_analysis,
        right_analysis
    )

    print("\n========== PALMISTRY REPORT ==========\n")
    print(report)