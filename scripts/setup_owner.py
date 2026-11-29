"""Provision the local installation owner's key without printing the secret."""
import os
from pathlib import Path
import secrets
import subprocess


def main():
    private = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".config") / "PhoSca"
    private.mkdir(parents=True, mode=0o700, exist_ok=True)
    key_file = private / "owner-key.txt"
    try:
        fd = os.open(key_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(secrets.token_urlsafe(32) + "\n")
    subprocess.run(
        ["docker", "compose", "exec", "-T", "backend", "python", "-m", "app.core.owner"],
        cwd=Path(__file__).resolve().parents[1], input=key_file.read_text(encoding="ascii"),
        text=True, check=True,
    )
    print(f"Your owner key is in {key_file}")


if __name__ == "__main__":
    main()
