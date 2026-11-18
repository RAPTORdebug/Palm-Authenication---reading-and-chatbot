from llm.src.search_rag import RAGSearch
from llm.src.prompts import PALM_ANALYSIS_PROMPT


class ReportGenerator:

    def __init__(self, rag_search=None):

        if rag_search is None:
            rag_search = RAGSearch()

        self.rag = rag_search

    def generate_report(self, left_analysis, right_analysis):

        palm_data = {
            "left_palm": left_analysis,
            "right_palm": right_analysis
        }

        queries = [
            "Traditional palmistry interpretations of the heart line",
            "Traditional palmistry interpretations of the head line",
            "Traditional palmistry interpretations of the life line",
            "Traditional palmistry interpretations of the fate line"
        ]

        context_parts = []

        for query in queries:

            results = self.rag.vectorstore.query(
                query,
                top_k=3
            )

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

        response = self.rag.llm.invoke(prompt)

        return response.content


if __name__ == "__main__":

    generator = ReportGenerator()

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

    report = generator.generate_report(
        left_analysis,
        right_analysis
    )

    print("\n========== GENERATED REPORT ==========\n")
    print(report)