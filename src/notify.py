"""Optional training notifications.

The original scripts called a Telegram helper that carried a hardcoded bot
token. That helper is not part of this release. Notifications are now opt-in
and configured purely through environment variables:

    export TELEGRAM_BOT_TOKEN=...
    export TELEGRAM_CHAT_ID=...

With the variables unset, `notify()` just prints to stdout. Nothing in the
training or evaluation path depends on it.
"""

import os


def notify(text: str) -> None:
    print(f"[notify] {text}")

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return

    try:
        import requests
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text},
            timeout=30,
        )
    except Exception as e:  # never let a notification break training
        print(f"[notify] failed: {e}")
