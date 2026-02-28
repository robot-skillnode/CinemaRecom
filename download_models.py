#!/usr/bin/env python3

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
import os

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def download_sentiment():
    print("\n📥 Скачивание модели cointegrated/rubert-tiny-sentiment-balanced...")
    path = os.path.join(MODELS_DIR, "sentiment")
    tokenizer = AutoTokenizer.from_pretrained("cointegrated/rubert-tiny-sentiment-balanced")
    model = AutoModelForSequenceClassification.from_pretrained("cointegrated/rubert-tiny-sentiment-balanced")
    tokenizer.save_pretrained(path)
    model.save_pretrained(path)
    print("✓ Модель сохранена в models/sentiment/")


def download_emotion_seara():
    print("\n📥 Скачивание модели seara/rubert-tiny2-russian-emotion-detection-ru-go-emotions...")
    path = os.path.join(MODELS_DIR, "emotion_seara")
    tokenizer = AutoTokenizer.from_pretrained("seara/rubert-tiny2-russian-emotion-detection-ru-go-emotions")
    model = AutoModelForSequenceClassification.from_pretrained("seara/rubert-tiny2-russian-emotion-detection-ru-go-emotions")
    tokenizer.save_pretrained(path)
    model.save_pretrained(path)
    print("✓ Модель сохранена в models/emotion_seara/")


def download_emotion_r1char9():
    print("\n📥 Скачивание модели r1char9/rubert-tiny2-ru-go-emotions...")
    path = os.path.join(MODELS_DIR, "emotion_r1char9")
    tokenizer = AutoTokenizer.from_pretrained("r1char9/rubert-tiny2-ru-go-emotions")
    model = AutoModelForSequenceClassification.from_pretrained("r1char9/rubert-tiny2-ru-go-emotions")
    tokenizer.save_pretrained(path)
    model.save_pretrained(path)
    print("✓ Модель сохранена в models/emotion_r1char9/")


def download_rugpt3():
    print("\n📥 Скачивание модели RuGPT3 (может занять время, ~1.1 Гб)...")
    path = os.path.join(MODELS_DIR, "rugpt3")
    tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
    model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
    tokenizer.save_pretrained(path)
    model.save_pretrained(path)
    print("✓ Модель сохранена в models/rugpt3/")


def download_all():
    download_sentiment()
    download_emotion_seara()
    download_emotion_r1char9()
    download_rugpt3()


def main():
    print("=" * 50)
    print("🎬 Загрузчик моделей для AI Кино Рекомендателя")
    print("=" * 50)
    print("\nВыберите модель для скачивания:")
    print("1. cointegrated/rubert-tiny-sentiment-balanced (позитив/негатив)")
    print("2. seara/rubert-tiny2-russian-emotion-detection-ru-go-emotions (6 эмоций)")
    print("3. r1char9/rubert-tiny2-ru-go-emotions (6 эмоций)")
    print("4. RuGPT3 (генерация текста)")
    print("5. Все модели сразу")
    print("0. Выход")

    choice = input("\nВаш выбор (0-5): ").strip()

    if choice == "1":
        download_sentiment()
    elif choice == "2":
        download_emotion_seara()
    elif choice == "3":
        download_emotion_r1char9()
    elif choice == "4":
        download_rugpt3()
    elif choice == "5":
        download_all()
    elif choice == "0":
        print("Выход.")
        return
    else:
        print("❌ Неверный выбор. Запустите скрипт снова.")
        return

    print("\n✅ Готово!")


if __name__ == "__main__":
    main()
