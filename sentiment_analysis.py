from transformers import pipeline


class Analyzer:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification",
            "typeform/distilbert-base-uncased-mnli"
        )

        self.sentiments = ["positive", "negative", "neutral"]
        self.threshold = 0.7

    def classify(self, text, labels):
        return self.classifier(text, candidate_labels=labels)

    def sentiment_analysis(self, text):
        result = self.classify(text, self.sentiments)

        sentiment = result["labels"][0]
        score = result["scores"][0]

        # Ignore low-confidence predictions.
        if score < self.threshold:
            sentiment = "uncertain"

        return {
            "sentiment": sentiment,
            "score": round(score, 3)
        }


def main():
    analyzer = Analyzer()

    while True:
        user_input = input("Enter a text: ").strip()

        if user_input.lower() == "/bye":
            break

        if not user_input:
            continue

        print(analyzer.sentiment_analysis(user_input))


if __name__ == "__main__":
    main()
