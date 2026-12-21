import dotenv
from transformers import pipeline
import os
from openai import OpenAI

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline('zero-shot-classification',
                                   'typeform/distilbert-base-uncased-mnli')

        self.messages = [
            {
                'role': 'system',
                'content': 'clasifica el sentimiento del texto como positivo, negativo o neutral'
            },
            {
                'role': 'user',
                'content': 'Me encanta este restaurante!'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: positive'
            },
            {
                'role': 'user',
                'content': 'el tiempo de espera fue demasiado'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: negative'
            },
            {
                'role': 'user',
                'content': 'tuve una exeriencia promedio, nada especial'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: neutral'
            }

        ]

    def sentiment_analysis(self, text):
        labels = ['health', 'sport', 'finance']

        result = self.classifier(text, candidate_labels=labels)

        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis(
        'fitness activity is good for our body')
    print(sentiment)


if __name__ == '__main__':
    main()
