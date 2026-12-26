from pathlib import Path
from urllib.request import urlretrieve


URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUTPUT = Path("data") / "tinyshakespeare" / "input.txt"


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(URL, OUTPUT)
    print(f"Dataset downloaded to {OUTPUT}")


if __name__ == "__main__":
    main()
