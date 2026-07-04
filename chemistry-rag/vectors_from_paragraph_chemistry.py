import openai
import csv
import sys
import os
import re
import time
API_BASE_URL= "https://api.groq.com/openai/v1"
MODEL_NAME = "llama-3.1-8b-instant"
API_KEY   = head -15 vectors_from_paragraph_chemistry.py
TIMEOUT = 300  # seconds - local LLMs can be slow


def _make_client():
    return openai.OpenAI(base_url=API_BASE_URL, api_key=API_KEY, timeout=TIMEOUT)


def summarize(source_text):
    client = _make_client()

    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a high school chemistry teacher. Respond with a summary of the text that is both accurate and easy to understand in the user message.",
            },
            {
                "role": "user",
                "content": source_text,
            }
        ],
        model=MODEL_NAME,
        stream=False,
    )
    return chat_completion.choices[0].message.content

def qgen(source_text):
    client = _make_client()

    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a high school chemistry teacher. Respond with a list of 10 questions that can be answered by the text in the user message. If the text discusses a theory, there must be a question about it. You must have at least one question about each of the chemical elements or compounds mentioned in the text. The text in the user message must contain specific answers to each question. Each question must be on its own line. Just list the questions without any introductory text or numbers.",
            },
            {
                "role": "user",
                "content": source_text,
            }
        ],
        model=MODEL_NAME,
        stream=False,
    )
    return chat_completion.choices[0].message.content

def agen(source_text, question):
    client = _make_client()

    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a high school chemistry teacher. Answer the student question strictly based on the context below.\n" + source_text,
            },
            {
                "role": "user",
                "content": question,
            }
        ],
        model=MODEL_NAME,
        stream=False,
    )
    return chat_completion.choices[0].message.content

def main():
    results = []
    arguments = sys.argv[1:]

    if len(arguments) < 2:
        print("Usage: python3 vectors_from_paragraph_chemistry.py <input.txt> <output.csv>")
        sys.exit(1)

    with open(arguments[0], 'r', newline='') as txtfile:
        txt_data = txtfile.read()

    # Fix: use blank-line splitting to separate chapters/paragraphs
    paras = re.split(r'\n\s*\n', txt_data.strip())

    # Limit to first 5 paragraphs
    total = min(5, len(paras))

    for i, p in enumerate(paras):
        if i >= 5:
            break

        p = p.strip()
        if not p:
            continue

        print(f"{i + 1} of {total}")

        # Generate summary once and reuse (avoid duplicate calls)
        summary = summarize(p)

        # Generate questions
        qs = qgen(p)

        for q in qs.splitlines():
            q = q.strip()
            if not q or not q.endswith("?"):
                continue

            print(f"  question: {q}")
            time.sleep(2)
            answer = agen(p, q)

            # CSV row: paragraph, summary, question, answer
            results.append([p, summary, q, answer])

    with open(arguments[1], 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["paragraph", "summary", "question", "answer"])
        for row in results:
            writer.writerow(row)

    print(f"\nDone. {len(results)} rows written to {arguments[1]}")

if __name__ == "__main__":
    main()
