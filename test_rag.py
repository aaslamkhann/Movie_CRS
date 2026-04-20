import requests
import sys

BASE_URL = "http://127.0.0.1:8000/rag"

CONVERSATION = [
    "Hi, I really enjoyed watching White Christmas. I like Bing Crosby. What should I watch next?",
    "I prefer classic movies from the 1950s. Any suggestions?",
    "I also enjoy musicals. Can you recommend something similar?",
    "What about something with a romantic storyline?",
]


def send_message(user_input: str, history: list) -> str:
    payload = {
        "userid": 1,
        "user_input": user_input,
        "history": history,
    }

    full_response = ""

    try:
        with requests.post(BASE_URL, json=payload, stream=True) as response:
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode("utf-8")
                    if decoded_line.startswith("data: "):
                        token = decoded_line[6:]
                        full_response += token
                        sys.stdout.buffer.write(token.encode("utf-8"))
                        sys.stdout.flush()

    except requests.exceptions.ConnectionError:
        print("\n[Error]: Could not connect to the API. Is FastAPI running on port 8005?")
    except requests.exceptions.RequestException as e:
        print(f"\n[Error]: {e}")

    return full_response


def run_conversation():
    history = []

    print("=" * 60)
    print("RAG Multi-Turn Conversation Test")
    print(f"Endpoint: {BASE_URL}")
    print("=" * 60)

    for turn_num, user_input in enumerate(CONVERSATION, start=1):
        print(f"\n[Turn {turn_num}]")
        print(f"User    : {user_input}")
        print(f"Assistant: ", end="", flush=True)

        assistant_reply = send_message(user_input, history)

        # Append both turns to history for next request
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": assistant_reply})

        print(f"\n[History so far: {len(history) // 2} turn(s)]\n")
        print("-" * 60)

    print("\n=== Conversation Complete ===")
    print(f"Total turns: {len(CONVERSATION)}")
    print(f"Total history entries: {len(history)}")


if __name__ == "__main__":
    run_conversation()