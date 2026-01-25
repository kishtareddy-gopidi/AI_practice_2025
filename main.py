import os

from chatbot import ChatBot


def main() -> None:
    model = os.getenv("OLLAMA_MODEL", "mistral")
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    bot = ChatBot(model=model, host=host)

    print("Ollama CLI Chat")
    print(f"- Model: {model}")
    print(f"- Host:  {host}")
    print("Commands: /reset, /exit")
    print()

    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return

        if not user:
            continue
        if user.lower() in {"/exit", "exit", "quit", "/quit"}:
            print("bye")
            return
        if user.lower() == "/reset":
            bot.reset()
            print("(reset)")
            continue

        try:
            reply = bot.ask(user)
        except Exception as e:
            print(f"error: {e}")
            continue

        print(f"bot> {reply}")


if __name__ == "__main__":
    main()
