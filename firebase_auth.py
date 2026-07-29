import os
import requests

_BASE = "https://identitytoolkit.googleapis.com/v1/accounts"


def _post(endpoint: str, payload: dict) -> dict:
    key = os.getenv("FIREBASE_WEB_API_KEY", "")
    url = f"{_BASE}:{endpoint}?key={key}"
    r = requests.post(url, json=payload, timeout=10)
    return r.json()


def sign_up(email: str, password: str) -> dict:
    """Create a new account. Returns user dict or raises on error."""
    data = _post("signUp", {"email": email, "password": password, "returnSecureToken": True})
    if "error" in data:
        raise ValueError(data["error"].get("message", "Sign-up failed"))
    return data


def sign_in(email: str, password: str) -> dict:
    """Sign in existing user. Returns user dict or raises on error."""
    data = _post("signInWithPassword", {
        "email": email, "password": password, "returnSecureToken": True
    })
    if "error" in data:
        msg = data["error"].get("message", "Sign-in failed")
        if msg == "EMAIL_NOT_FOUND":
            raise ValueError("No account found with that email.")
        if msg == "INVALID_PASSWORD":
            raise ValueError("Incorrect password.")
        if msg in ("INVALID_LOGIN_CREDENTIALS", "INVALID_EMAIL"):
            raise ValueError("Invalid email or password.")
        raise ValueError(msg)
    return data


def send_password_reset(email: str) -> None:
    """Send a password reset email."""
    data = _post("sendOobCode", {"requestType": "PASSWORD_RESET", "email": email})
    if "error" in data:
        raise ValueError(data["error"].get("message", "Reset failed"))
