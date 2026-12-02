"""Local user session and theme preference persistence."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path


PROFILE_PATH = str(Path(__file__).resolve().parent / "user_profile.json")


@dataclass
class UserProfile:
    email: str = ""
    display_name: str = ""
    theme: str = "dark"
    remember_me: bool = True

    @property
    def initials(self) -> str:
        parts = [p for p in self.display_name.strip().split() if p]
        if len(parts) >= 2:
            return (parts[0][0] + parts[1][0]).upper()
        if parts:
            return parts[0][:2].upper()
        if self.email:
            return self.email[:2].upper()
        return "US"


def derive_name_from_email(email: str) -> str:
    local = email.split("@")[0] if "@" in email else email
    cleaned = local.replace(".", " ").replace("_", " ").replace("-", " ").strip()
    return " ".join(w.capitalize() for w in cleaned.split()) or "Researcher"


def load_user_profile(path: str = PROFILE_PATH) -> UserProfile:
    if not os.path.isfile(path):
        return UserProfile()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return UserProfile(
            email=data.get("email", ""),
            display_name=data.get("display_name", ""),
            theme=data.get("theme", "dark"),
            remember_me=bool(data.get("remember_me", True)),
        )
    except Exception:
        return UserProfile()


def save_user_profile(profile: UserProfile, path: str = PROFILE_PATH) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(profile), f, indent=2)
