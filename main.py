from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
import os
import re

app = Flask(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


# - "emotion_r1char9"   r1char9/rubert-tiny2-ru-go-emotions
# - "emotion_seara"     seara/rubert-tiny2-russian-emotion-detection-ru-go-emotions
# - "sentiment"         cointegrated/rubert-tiny-sentiment-balanced
MODEL_NAME = "emotion_r1char9"

analysis_path = os.path.join(MODELS_DIR, MODEL_NAME)

analysis_tokenizer = AutoTokenizer.from_pretrained(analysis_path)
analysis_model = AutoModelForSequenceClassification.from_pretrained(analysis_path)

analyzer = pipeline(
    "sentiment-analysis",
    model=analysis_model,
    tokenizer=analysis_tokenizer,
    top_k=None
)

rugpt3_path = os.path.join(MODELS_DIR, "rugpt3")
rugpt3_tokenizer = AutoTokenizer.from_pretrained(rugpt3_path)
rugpt3_model = AutoModelForCausalLM.from_pretrained(rugpt3_path)

def extract_film_title(text: str) -> str:
    if not text:
        return ""

    match = re.search(r'«([^»]{2,100})»', text)
    if match:
        return match.group(1).strip()

    return text.strip().splitlines()[0][:80].strip()


def generate_recommendation(mood: str) -> str:
    examples = "«Форрест Гамп», «Зелёная миля», «Начало», «Интерстеллар»"


    prompt = (f"Посоветуй один популярный фильм для человека с {mood} настроением. "
              f"Ответь ТОЛЬКО названием в кавычках "". Примеры: {examples}.")


    inputs = rugpt3_tokenizer(prompt, return_tensors="pt")

    outputs = rugpt3_model.generate(
        **inputs,
        max_new_tokens=30,       # макс. длина ответа
        min_new_tokens=5,        # мин. длина ответа
        do_sample=True,          # случайная выборка
        top_p=0.85,              # фильтр по вероятности
        top_k=50,                # топ-50 токенов
        temperature=0.7,         # креативность (0.3–1.0)
        repetition_penalty=1.2,  # штраф за повторы
        num_return_sequences=3,  # 3 варианта ответа
        no_repeat_ngram_size=2   # без повторов фраз
    )

    for output in outputs:
        text = rugpt3_tokenizer.decode(output, skip_special_tokens=True)
        generated = text[len(prompt):].strip()  # убираем промпт
        if generated and len(generated) > 2:
            return generated

    return generated


EMOTION_TO_MOOD = {
    "admiration": "восхищённое", "amusement": "весёлое", "anger": "злое",
    "annoyance": "раздражённое", "approval": "одобрительное", "caring": "заботливое",
    "confusion": "растерянное", "curiosity": "любопытное", "desire": "взволнованное",
    "disappointment": "разочарованное", "disapproval": "неодобрительное",
    "disgust": "отвращённое", "embarrassment": "смущённое", "excitement": "возбуждённое",
    "fear": "тревожное", "gratitude": "благодарное", "grief": "скорбящее",
    "joy": "радостное", "love": "влюблённое", "nervousness": "нервное",
    "optimism": "оптимистичное", "pride": "гордое", "realization": "озарённое",
    "relief": "облегчённое", "remorse": "раскаивающееся", "sadness": "грустное",
    "surprise": "удивлённое", "neutral": "нейтральное"
}

EMOTION_TO_RU = {
    "admiration": "восхищение", "amusement": "веселье", "anger": "злость",
    "annoyance": "раздражение", "approval": "одобрение", "caring": "забота",
    "confusion": "непонимание", "curiosity": "любопытство", "desire": "желание",
    "disappointment": "разочарование", "disapproval": "неодобрение",
    "disgust": "отвращение", "embarrassment": "смущение", "excitement": "возбуждение",
    "fear": "страх", "gratitude": "признательность", "grief": "горе",
    "joy": "радость", "love": "любовь", "nervousness": "нервозность",
    "optimism": "оптимизм", "pride": "гордость", "realization": "осознание",
    "relief": "облегчение", "remorse": "раскаяние", "sadness": "грусть",
    "surprise": "удивление", "neutral": "нейтрально"
}


def get_mood(label: str) -> str:
    return EMOTION_TO_MOOD.get(label, "нейтральное")


def translate(label: str) -> str:
    return EMOTION_TO_RU.get(label, label)

@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form.get("message", "")

        results = analyzer(user_text)[0]

        top_result = max(results, key=lambda x: x["score"])
        label = top_result["label"]
        score = top_result["score"]

        mood = get_mood(label)
        ru_label = translate(label)

        ai_text = generate_recommendation(mood)
        film_title = extract_film_title(ai_text)

        recommendation = f"Эмоция: <b>{ru_label}</b> ({score:.1%})<br>Рекомендация: {film_title}"

    return render_template("index.html", recommendation=recommendation, user_text=user_text)


if __name__ == "__main__":
    app.run(debug=True)
