"""Step 0: download the four raw CSV files (links are in config.py)."""
import urllib.request
import config


def main():
    config.RAW.mkdir(parents=True, exist_ok=True)
    for name, url in config.FILES.items():
        target = config.RAW / name
        if target.exists() and target.stat().st_size > 0:
            print(f"  already present: {name}")
            continue
        print(f"  downloading {url}")
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(target)


if __name__ == "__main__":
    main()
